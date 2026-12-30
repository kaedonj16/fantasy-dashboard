"""Autopilot page body: the real Phase 1 page.

Renders the acting account's real Autopilot state for one league:
the stored mode and guardrail settings (autopilot_store), the live
plan's swap groups (autopilot_plan, built from the site's own start
score engines against a fresh ESPN roster read), the real roster in
the protected-players editor, and the append-only audit log as the
activity feed. Actions post to routes/autopilot_bp.py; execution runs
through autopilot_execute with every guardrail re-checked live.

The page has no header block: it starts with the hero card (Kaedon,
2026-11-25, from his phone screenshot of the earlier mock). Access is
gated by autopilot_access in the route before this builder runs.
"""
from __future__ import annotations

import html
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

_ET = ZoneInfo("America/New_York")

_CSS = """
.ap-wrap{max-width:880px;margin:0 auto;padding:6px 2px 96px}
.ap-back{margin:0 0 8px;font-size:13px}
.ap-back a{color:var(--accent);font-weight:600;text-decoration:none}
.ap-card{background:var(--card);border:1px solid var(--border);border-radius:var(--radius);
box-shadow:0 1px 3px rgba(18,45,75,.07);padding:12px;margin-bottom:12px}
:root[data-theme='dark'] .ap-card{box-shadow:0 2px 10px rgba(0,0,0,.35)}
.ap-h2{font-size:16px;font-weight:800;color:var(--text);margin:0 0 2px}
.ap-card-sub{font-size:12.5px;color:var(--text-muted);margin:0 0 8px}
.ap-hero-head{display:flex;align-items:flex-start;gap:12px;flex-wrap:wrap}
.ap-hero-title{font-size:19px;font-weight:900;color:var(--text);margin:0}
.ap-hero-sub{font-size:13px;color:var(--text-muted);margin:4px 0 0;max-width:520px}
.ap-pill{display:inline-flex;align-items:center;gap:6px;font-size:11.5px;font-weight:700;
color:var(--accent);background:var(--accent-soft);border-radius:var(--radius-pill);padding:4px 10px;white-space:nowrap}
.ap-dot{width:7px;height:7px;border-radius:50%;background:var(--accent);flex:0 0 auto}
.ap-banner{font-size:13px;font-weight:700;color:var(--text);background:var(--accent-soft);
border-radius:10px;padding:10px 12px;margin-top:12px}
.ap-banner-warn{background:var(--row);border:1px solid var(--grid)}
.ap-seg{position:relative;overflow:hidden;display:flex;background:var(--row);border:1px solid var(--grid);
border-radius:10px;padding:3px;gap:3px;margin:14px 0 12px;max-width:420px}
.ap-seg button{flex:1;border:0;background:transparent;color:var(--text-muted);font:inherit;
font-size:13.5px;font-weight:700;padding:7px 0;border-radius:8px;cursor:pointer;
transition:background .2s ease,color .2s ease}
.ap-seg button.ap-on{background:var(--accent);color:var(--on-accent)}
.ap-seg.ap-arming::after{content:"";position:absolute;inset:0;pointer-events:none;
background:linear-gradient(100deg,transparent 20%,color-mix(in srgb,var(--accent) 28%,transparent) 50%,transparent 80%);
transform:translateX(-100%);animation:apSweep .5s ease-out forwards}
@keyframes apSweep{to{transform:translateX(100%)}}
.ap-seg::before{content:"";position:absolute;inset:0;border-radius:10px;pointer-events:none;
box-shadow:inset 0 0 0 2px color-mix(in srgb,var(--accent) 60%,transparent);opacity:0}
.ap-seg.ap-arming::before{animation:apRingFade .55s ease-out}
@keyframes apRingFade{0%{opacity:.9}100%{opacity:0}}
.ap-hero{position:relative;overflow:hidden}
.ap-hero::after{content:"";position:absolute;inset:0;border-radius:var(--radius);pointer-events:none;
background:linear-gradient(100deg,transparent 25%,color-mix(in srgb,var(--accent) 15%,transparent) 50%,transparent 75%);
transform:translateX(-100%);opacity:0}
.ap-hero.ap-arming::after{animation:apHeroSheen .55s ease-out}
@keyframes apHeroSheen{0%{transform:translateX(-100%);opacity:1}100%{transform:translateX(100%);opacity:1}}
.ap-live .ap-view:not([hidden]){animation:apViewIn .3s ease-out}
@keyframes apViewIn{from{opacity:0;transform:translateY(5px)}to{opacity:1;transform:translateY(0)}}
.ap-swap-out{opacity:0;transform:translateY(4px);transition:opacity .18s ease,transform .18s ease}
.ap-swap-in{animation:apViewIn .32s ease-out}
.ap-nextrun{display:flex;align-items:center;gap:12px;background:var(--accent-soft);
border-radius:10px;padding:10px 12px;margin:0 0 12px}
.ap-nextrun-main{font-size:14px;font-weight:800;color:var(--text);margin-top:1px}
.ap-nextrun .ap-btn{margin-left:auto;flex:0 0 auto}
.ap-quiet{font-size:13.5px;color:var(--text-muted);background:var(--row);border:1px solid var(--grid);
border-radius:10px;padding:12px 14px}
.ap-quiet b{color:var(--text)}
.ap-error{font-size:13.5px;color:var(--text);background:var(--row);border:1px solid var(--grid);
border-radius:10px;padding:12px 14px}
.ap-move{position:relative;padding:12px 0 10px;border-top:1px solid var(--grid);
transition:opacity .2s ease}
.ap-move.ap-running{opacity:.78}
.ap-sheen{position:absolute;inset:0;overflow:hidden;pointer-events:none}
.ap-sheen i{display:block;width:100%;height:100%;
background:linear-gradient(100deg,transparent 30%,color-mix(in srgb,var(--accent) 14%,transparent) 50%,transparent 70%);
transform:translateX(-100%)}
.ap-move.ap-done .ap-sheen i{animation:apRowSweep .5s ease-out .1s}
@keyframes apRowSweep{to{transform:translateX(100%)}}
.ap-move.ap-shake{animation:apShake .3s ease-out}
@keyframes apShake{0%,100%{transform:translateX(0)}20%{transform:translateX(-4px)}60%{transform:translateX(4px)}}
.ap-move::before{content:"";position:absolute;left:-12px;top:0;bottom:0;width:3px;
background:var(--win);transform:scaleY(0);transition:transform .3s ease}
.ap-move.ap-done::before{transform:scaleY(1)}
.ap-move.ap-failed::before{background:var(--loss,var(--text-subtle))}
.ap-gaprow{border:1px dashed var(--grid);border-radius:10px;padding:12px;margin-top:10px;
background:var(--row)}
.ap-gap-t{font-size:12.5px;color:var(--text-muted);margin-top:3px;line-height:1.4}
.ap-gap-t b{color:var(--text)}
.ap-gap-list{margin-top:7px}
.ap-move-top{display:flex;align-items:flex-start;gap:10px}
.ap-tag{font-size:10px;font-weight:800;letter-spacing:.05em;text-transform:uppercase;color:var(--accent);
background:var(--accent-soft);border-radius:6px;padding:3px 7px;flex:0 0 auto;margin-top:2px}
.ap-move-main{flex:1;min-width:0}
.ap-move-title{font-size:14.5px;font-weight:700;color:var(--text);line-height:1.3}
.ap-move-why{font-size:12.5px;color:var(--text-muted);margin-top:2px;line-height:1.35}
.ap-move-actions{display:flex;align-items:center;gap:10px;margin-top:9px}
.ap-delta{display:inline-block;font-size:15px;font-weight:800;color:var(--win);flex:0 0 auto}
.ap-move.ap-done .ap-delta{animation:apDeltaSettle .35s ease-out .1s}
@keyframes apDeltaSettle{0%{transform:scale(1.22)}100%{transform:scale(1)}}
.ap-qcount{display:inline-block}
.ap-qcount.ap-tick{animation:apTick .4s ease-out}
@keyframes apTick{0%{transform:scale(1)}35%{transform:scale(1.35)}100%{transform:scale(1)}}
.ap-delta-neg{color:var(--text-muted)}
.ap-move-actions .ap-spacer{flex:1}
.ap-dismiss{border:0;background:transparent;color:var(--text-subtle);font:inherit;font-size:16px;
line-height:1;cursor:pointer;padding:4px 5px;flex:0 0 auto}
.ap-wrap [hidden]{display:none!important}
.ap-btn{display:inline-flex;align-items:center;justify-content:center;height:32px;padding:0 14px;
background:var(--accent);color:var(--on-accent);border:1px solid var(--accent);font:inherit;
font-size:13px;font-weight:700;border-radius:var(--radius-pill);cursor:pointer;white-space:nowrap;
transition:opacity .2s ease,background .2s ease}
.ap-btn[disabled]{opacity:.55;cursor:default}
.ap-btn.ap-busy::before{content:"";width:12px;height:12px;margin-right:7px;border-radius:50%;
border:2px solid color-mix(in srgb,currentColor 35%,transparent);border-top-color:currentColor;
animation:apSpin .7s linear infinite;flex:0 0 auto}
@keyframes apSpin{to{transform:rotate(360deg)}}
.ap-btn-ghost{background:var(--card);color:var(--text);border-color:var(--border)}
.ap-actions{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-top:12px}
.ap-flash{font-size:12.5px;color:var(--accent);font-weight:600}
.ap-status{font-size:10.5px;font-weight:800;letter-spacing:.04em;text-transform:uppercase;
border-radius:6px;padding:3px 7px;flex:0 0 auto;display:inline-flex;align-items:center;gap:5px}
.ap-st-ok{color:var(--win);background:var(--row)}
.ap-st-fail{color:var(--text);background:var(--row)}
.ap-st-skip{color:var(--text-muted);background:var(--row)}
.ap-st-queue{color:var(--accent);background:var(--accent-soft)}
.ap-check{display:inline-block}
.ap-check path{stroke-dasharray:100;stroke-dashoffset:100}
.ap-done .ap-check path{animation:apDraw .45s ease-out .05s forwards}
@keyframes apDraw{to{stroke-dashoffset:0}}
.ap-autonext-lab{font-size:10.5px;font-weight:800;letter-spacing:.07em;text-transform:uppercase;color:var(--accent)}
.ap-sumrow{display:flex;justify-content:space-between;gap:14px;padding:8px 0;border-top:1px solid var(--grid);
font-size:13px;color:var(--text-muted)}
.ap-sumrow b{color:var(--text);text-align:right}
.ap-rowline{display:flex;align-items:center;gap:14px;
padding:9px 0;border-top:1px solid var(--grid)}
.ap-rowline:first-of-type{border-top:none}
.ap-lab{flex:1 1 auto;min-width:0;font-size:13.5px;font-weight:700;color:var(--text)}
.ap-ctl{flex:0 0 auto;display:flex;align-items:center;justify-content:flex-end}
.ap-faab{display:inline-flex;align-items:center;gap:5px;white-space:nowrap}
.ap-faab-input{width:76px;box-sizing:border-box;font:inherit;padding:4px 8px;
border:1px solid var(--border);border-radius:8px;background:var(--card);color:var(--text)}
.ap-lab small{display:block;font-size:12px;font-weight:400;color:var(--text-muted);margin-top:1px}
.ap-chips{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
.ap-chip{display:inline-flex;align-items:center;gap:6px;font-size:12.5px;font-weight:700;color:var(--text);
background:var(--row);border:1px solid var(--grid);border-radius:var(--radius-pill);padding:5px 8px 5px 11px}
.ap-chip button{border:0;background:transparent;color:var(--text-subtle);font-size:14px;cursor:pointer;
padding:0 2px;line-height:1}
.ap-roster{display:flex;gap:8px;flex-wrap:wrap;margin-top:8px}
.ap-roster button{font:inherit;font-size:12.5px;font-weight:600;color:var(--text-muted);
background:var(--card);border:1px solid var(--border);border-radius:var(--radius-pill);padding:5px 11px;cursor:pointer}
.ap-roster button:hover{color:var(--accent);border-color:var(--accent)}
.ap-note{font-size:12.5px;color:var(--text-muted);border-top:1px solid var(--grid);
margin:14px 0 0;padding-top:10px}
.ap-apply-confirm{padding:10px 0 2px}
.ap-apply-result{margin-top:8px}
.ap-grid2{display:grid;grid-template-columns:1fr 1fr;gap:8px 26px}
@media(max-width:700px){.ap-grid2{grid-template-columns:1fr}}
.ap-run{display:flex;gap:10px;padding:8px 0;border-top:1px solid var(--grid);font-size:13px}
.ap-run:first-of-type{border-top:none}
.ap-when{font-weight:800;color:var(--text);flex:0 0 86px}
.ap-what{color:var(--text-muted)}
.ap-what b{color:var(--text)}
.ap-log{display:flex;gap:10px;padding:9px 0;border-top:1px solid var(--grid);align-items:flex-start}
.ap-log:first-of-type{border-top:none}
.ap-log-ic{flex:0 0 auto;margin-top:1px}
.ap-log-ok{color:var(--win)}
.ap-log-fail{color:var(--text)}
.ap-log-skip{color:var(--text-subtle)}
.ap-log-queue{color:var(--accent)}
.ap-log-main{flex:1;font-size:13px;color:var(--text);min-width:0}
.ap-log-main small{display:block;font-size:12px;color:var(--text-muted);margin-top:1px}
@media (prefers-reduced-motion: reduce){
.ap-wrap *, .ap-wrap *::before, .ap-wrap *::after{animation:none!important;transition:none!important}}
"""

_SLOT_NAMES = {
    0: "QB", 2: "RB", 3: "RB/WR", 4: "WR", 5: "WR/TE", 6: "TE",
    7: "Superflex", 16: "DEF", 17: "K", 20: "Bench", 21: "IR", 23: "FLEX",
}

_CHECK_SVG = (
    '<svg class="ap-check" width="12" height="12" viewBox="0 0 24 24" fill="none" '
    'stroke="currentColor" stroke-width="3.2" stroke-linecap="round" '
    'stroke-linejoin="round"><path pathLength="100" d="M4.5 12.5l5 5L19.5 7"/></svg>'
)

# Shared ring-to-check template (classes in dashboard.css .br-ring-check;
# same markup window.brRingCheckSVG returns in app.js). The ring sweeps
# while a move executes and resolves into the drawn check on completion.
_RING_RUNNING_SVG = (
    '<svg class="br-ring-check is-running" viewBox="0 0 24 24" aria-hidden="true">'
    '<circle class="br-rc-track" cx="12" cy="12" r="8"></circle>'
    '<circle class="br-rc-prog" cx="12" cy="12" r="8"></circle>'
    '<path class="br-rc-check" pathLength="100" d="M8 12.5l2.6 2.6L16 9.5"></path></svg>'
)
_RING_DONE_SVG = (
    '<svg class="br-ring-check is-done" viewBox="0 0 24 24" aria-hidden="true">'
    '<circle class="br-rc-track" cx="12" cy="12" r="8"></circle>'
    '<circle class="br-rc-prog" cx="12" cy="12" r="8"></circle>'
    '<path class="br-rc-check" pathLength="100" d="M8 12.5l2.6 2.6L16 9.5"></path></svg>'
)


def _slot_name(slot_id) -> str:
    try:
        return _SLOT_NAMES.get(int(slot_id), f"slot {slot_id}")
    except (TypeError, ValueError):
        return ""


def _fmt_score(value) -> str:
    try:
        return f"{float(value):.1f}"
    except (TypeError, ValueError):
        return ""


def _fmt_delta(value) -> str:
    try:
        return f"{float(value):+.1f}"
    except (TypeError, ValueError):
        return ""


def _swap_title(swap: dict) -> str:
    ins = swap.get("in") or []
    outs = swap.get("out") or []

    def label(entry):
        pos = f" ({entry['pos']})" if entry.get("pos") else ""
        return f"{entry.get('name') or 'Player'}{pos}"

    if len(ins) == 1 and len(outs) == 1:
        slot = _slot_name(ins[0].get("to_slot"))
        return f"Start {label(ins[0])} at {slot} over {label(outs[0])}"
    if ins and outs:
        return (
            "Start " + ", ".join(label(x) for x in ins)
            + " over " + ", ".join(label(x) for x in outs)
        )
    if ins:
        slot = _slot_name(ins[0].get("to_slot"))
        return f"Start {label(ins[0])} at {slot}"
    if outs:
        return "Bench " + ", ".join(label(x) for x in outs)
    return "Lineup move"


def _ir_title(swap: dict) -> str:
    entries = swap.get("ir") or []
    if entries:
        return f"Move {entries[0].get('name') or 'Player'} to IR"
    return "Move a player to IR"


def _gap_title(gap: dict) -> str:
    return f"No {gap.get('slot') or 'player'} available"


def _gap_why(gap: dict) -> str:
    starter = gap.get("starter_name")
    if gap.get("reason") == "bye" and starter:
        what = f"{html.escape(str(starter))} is on bye"
    elif gap.get("reason") == "no_game" and starter:
        what = f"{html.escape(str(starter))} has no game this week"
    else:
        what = "This slot is empty"
    return f"{what}, and no rostered player can fill the slot."


def _slot_keys(row: dict, id_field: str, name_field: str) -> set:
    keys = set()
    if row.get(id_field) is not None:
        keys.add(("id", str(row[id_field])))
    if row.get(name_field):
        keys.add(("name", str(row[name_field])))
    return keys


def _reconciled_gaps(gaps: List[dict], cascades: List[dict],
                     period) -> List[dict]:
    """Plan gaps the cascade state has moved past.

    The stored plan is built before the cascade step runs, so its
    coverage gaps can lag the cascade: a gap whose cascade for the
    same week and slot is filled is not a hole anymore, and a gap
    with a live cascade (proposed or awaiting processing) is carried
    by its cascade row. Neither may render as a gap the next run
    cannot fill. Gaps with no cascade for the slot, or only an
    exhausted or stopped one, render as before: the hole is real.
    """
    if not gaps:
        return []
    covered = set()
    for cascade in cascades or []:
        if period and cascade.get("scoring_period") \
                and int(cascade["scoring_period"]) != int(period):
            continue
        if str(cascade.get("status") or "") in (
                "filled", "proposed", "awaiting_processing"):
            covered |= _slot_keys(cascade, "gap_slot_id", "gap_slot")
    if not covered:
        return list(gaps)
    return [
        gap for gap in gaps
        if not (_slot_keys(gap, "slot_id", "slot") & covered)
    ]


def _gap_rows(gaps: List[dict]) -> str:
    """Coverage-gap blocks: informational, never Accept-able.

    Each gap names its ranked pickup targets (best first) for the
    waiver cascade. The gap row itself carries no Accept button: the
    executable surface is the cascade row below it (seeded Tuesday
    nights when waivers are on), which walks this same target list.
    """
    rows = ""
    for gap in gaps or []:
        targets = gap.get("targets") or []
        if targets:
            lines = ""
            for i, t in enumerate(targets, 1):
                avail = (
                    "Free agent"
                    if t.get("availability") == "free_agent"
                    else "On waivers"
                )
                clear = t.get("waiver_clear")
                if t.get("availability") != "free_agent" and clear:
                    avail += f", clears {html.escape(str(clear))}"
                lines += (
                    f'<div class="ap-gap-t">{i}. <b>'
                    f'{html.escape(str(t.get("name") or "Player"))}</b>'
                    f' ({html.escape(str(t.get("pos") or ""))})'
                    f' &middot; start score {_fmt_score(t.get("score"))}'
                    f' &middot; {avail}</div>'
                )
            targets_html = (
                '<div class="ap-gap-list">'
                '<div class="ap-gap-t"><b>Pickup targets, best first:</b></div>'
                f"{lines}</div>"
            )
        else:
            targets_html = (
                '<div class="ap-gap-list"><div class="ap-gap-t">'
                "No pickup target found in the free-agent pool.</div></div>"
            )
        rows += f"""
      <div class="ap-gaprow">
        <div class="ap-move-top">
          <span class="ap-tag">Coverage</span>
          <div class="ap-move-main">
            <div class="ap-move-title">{html.escape(_gap_title(gap))}</div>
            <div class="ap-move-why">{_gap_why(gap)}</div>
            {targets_html}
          </div>
        </div>
      </div>"""
    return rows


_CASCADE_STATUS = {
    "awaiting_processing": ("Claim placed", "ap-st-queue"),
    "filled": ("Filled", "ap-st-ok"),
    "exhausted": ("Out of targets", "ap-st-skip"),
    "stopped": ("Stopped", "ap-st-fail"),
}


def _cascade_rows(cascades: List[dict], mode: str, period) -> str:
    """Waiver cascade rows for the current week: one per coverage gap.

    Distinct from lineup rows and gap rows: the title names the
    pickup, the why line carries the target's availability and the
    cascade's position in its list, and the actions follow the mode:
    Accept / Skip in Approve while a step is proposed, a Cancel claim
    action while a claim is placed, and status only in Auto.
    """
    rows = ""
    for cascade in cascades or []:
        if period and cascade.get("scoring_period") \
                and int(cascade["scoring_period"]) != int(period):
            continue
        targets = cascade.get("targets") or []
        index = int(cascade.get("current_index") or 0)
        status = str(cascade.get("status") or "")
        slot = html.escape(str(cascade.get("gap_slot") or "a slot"))
        target = targets[index] if index < len(targets) else {}
        tname = html.escape(str(target.get("name") or "A player"))
        tpos = html.escape(str(target.get("pos") or ""))
        position = f" ({tpos})" if tpos else ""
        cascade_id = int(cascade.get("id") or 0)
        actions = ""
        chip = ""
        is_upgrade = cascade.get("gap_reason") == "upgrade"
        starter_name = html.escape(
            str(cascade.get("starter_name") or "the starter"))
        if status == "proposed":
            if target.get("availability") == "free_agent":
                avail = "Free agent: added right away when the step runs."
            else:
                avail = "On waivers: the claim goes in when the step runs."
                clear = target.get("waiver_clear")
                if clear:
                    avail += f" Clears {html.escape(str(clear))}."
            if is_upgrade:
                why = (
                    f"Cascade target {index + 1} of {len(targets)} for "
                    f"the {slot} upgrade. {avail} If a roster spot is "
                    f"needed, Autopilot drops {starter_name}, the "
                    "starter being upgraded (protected players are "
                    "never dropped)."
                )
                title = f"Upgrade {slot}: add {tname}{position} over {starter_name}"
            else:
                why = (
                    f"Cascade target {index + 1} of {len(targets)} for the "
                    f"{slot} gap. {avail} If a roster spot is needed, "
                    "Autopilot drops your lowest-value bench player "
                    "(protected players are never dropped)."
                )
                title = f"Add {tname}{position} for the {slot} gap"
            if mode == "approve":
                actions = f"""
        <div class="ap-move-actions">
          <span class="ap-spacer"></span>
          <span class="ap-status ap-st-ok" data-ap-outcome hidden></span>
          <button class="ap-btn" type="button" data-ap-cascade-accept="{cascade_id}">Accept</button>
          <button class="ap-dismiss" type="button" data-ap-cascade-skip="{cascade_id}" aria-label="Skip this target">&times;</button>
        </div>"""
            else:
                chip = '<span class="ap-status ap-st-queue">Queued</span>'
        elif status == "awaiting_processing":
            placed = next(
                (t for t in targets
                 if int(t.get("player_id") or 0)
                 == int(cascade.get("claim_target_id") or 0)),
                target)
            pname = html.escape(str(placed.get("name") or "A player"))
            title = (f"Claim in for {pname} for the {slot} upgrade"
                     if is_upgrade else
                     f"Claim in for {pname} for the {slot} gap")
            why = (
                "The claim processes at the league's next waiver run. "
                "If it does not go through, the cascade moves to the "
                "next target the following evening."
            )
            chip = '<span class="ap-status ap-st-queue">Claim placed</span>'
            actions = f"""
        <div class="ap-move-actions">
          <span class="ap-spacer"></span>
          <button class="ap-btn ap-btn-ghost" type="button" data-ap-cascade-cancel="{cascade_id}">Cancel claim</button>
        </div>"""
        elif status == "filled":
            title = (f"{slot} upgraded" if is_upgrade
                     else f"{slot} gap filled")
            why = "The pickup is on your roster, verified by re-read."
            label, cls = _CASCADE_STATUS["filled"]
            chip = f'<span class="ap-status {cls}">{label}</span>'
        elif status == "exhausted":
            title = f"No targets left for the {slot} gap"
            why = ("The cascade worked its whole ranked list and the "
                   "spot is still open.")
            label, cls = _CASCADE_STATUS["exhausted"]
            chip = f'<span class="ap-status {cls}">{label}</span>'
        elif status == "stopped":
            title = f"Cascade stopped for the {slot} gap"
            reason = cascade.get("stop_reason") or ""
            why = html.escape(str(reason)) if reason else \
                "A guardrail or a rejection stopped this cascade."
            label, cls = _CASCADE_STATUS["stopped"]
            chip = f'<span class="ap-status {cls}">{label}</span>'
        else:
            continue
        rows += f"""
      <div class="ap-move" data-ap-cascade="{cascade_id}">
        <div class="ap-move-top">
          <span class="ap-tag">Waivers</span>
          <div class="ap-move-main">
            <div class="ap-move-title">{title}</div>
            <div class="ap-move-why">{why}</div>
          </div>
          {chip}
        </div>{actions}
      </div>"""
    return rows


def _swap_why(swap: dict, issues_by_canon: Dict[str, dict]) -> str:
    if swap.get("kind") == "ir":
        return ("He cannot play this week, and the IR slot is open. "
                "Frees a bench spot.")
    ins = swap.get("in") or []
    outs = swap.get("out") or []
    parts: List[str] = []
    if len(ins) == 1 and len(outs) == 1:
        si, so = _fmt_score(ins[0].get("score")), _fmt_score(outs[0].get("score"))
        if si and so:
            parts.append(f"Start score <b>{si}</b> vs {so}")
    elif ins:
        parts.append("Raises the lineup's blended start score")
    for entry in outs:
        if entry.get("to_slot") is not None and int(entry["to_slot"]) == 21:
            parts.append(
                f"{html.escape(str(entry.get('name') or 'He'))} moves to "
                "the IR slot, not the bench")
            break
    for entry in list(outs) + list(ins):
        issue = issues_by_canon.get(str(entry.get("canon_id") or ""))
        if issue and issue.get("detail"):
            parts.append(html.escape(str(issue["detail"])))
            break
    return " &middot; ".join(parts)


def _audit_icon(action: str) -> str:
    if action == "executed":
        return (
            '<svg class="ap-log-ic ap-log-ok" width="18" height="18" viewBox="0 0 24 24" '
            'fill="none" stroke="currentColor" stroke-width="2.4"><circle cx="12" cy="12" '
            'r="10" stroke-opacity=".35"/><path d="M8 12.5l2.6 2.6L16 9.5"/></svg>'
        )
    if action == "failed":
        return (
            '<svg class="ap-log-ic ap-log-fail" width="18" height="18" viewBox="0 0 24 24" '
            'fill="none" stroke="currentColor" stroke-width="2.4"><circle cx="12" cy="12" '
            'r="10" stroke-opacity=".4"/><path d="M12 7v6M12 16.5v.5"/></svg>'
        )
    if action == "skipped":
        return (
            '<svg class="ap-log-ic ap-log-skip" width="18" height="18" viewBox="0 0 24 24" '
            'fill="none" stroke="currentColor" stroke-width="2.4"><circle cx="12" cy="12" '
            'r="10" stroke-opacity=".4"/><path d="M8 8l8 8M16 8l-8 8"/></svg>'
        )
    return (
        '<svg class="ap-log-ic ap-log-queue" width="18" height="18" viewBox="0 0 24 24" '
        'fill="none" stroke="currentColor" stroke-width="2.4"><circle cx="12" cy="12" '
        'r="10" stroke-opacity=".4"/><path d="M12 7v5l3.5 2"/></svg>'
    )


_AUDIT_LABEL = {
    "executed": ("Executed", "ap-st-ok"),
    "planned": ("Planned", "ap-st-queue"),
    "approved": ("Approved", "ap-st-queue"),
    "skipped": ("Skipped", "ap-st-skip"),
    "failed": ("Failed", "ap-st-fail"),
}


def _fmt_time(value) -> str:
    """Render a stored timestamp in Eastern time.

    Audit rows are stored as TIMESTAMPTZ (UTC); the page's schedule
    copy is all Eastern, so activity times convert to ET here instead
    of printing the UTC wall clock. A naive value is read as UTC.
    """
    try:
        if isinstance(value, str):
            value = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(_ET).strftime("%b %-d, %-I:%M %p")
    except Exception:
        return str(value or "")[:16]


_JS = """
<script>
(function(){
  var root=document.getElementById('apRoot'); if(!root){return;}
  root.classList.add('ap-live');
  var PLATFORM=root.getAttribute('data-ap-platform'),SEASON=root.getAttribute('data-ap-season'),
      LEAGUE=root.getAttribute('data-ap-league');
  var base='/api/autopilot/'+PLATFORM+'/'+SEASON+'/'+LEAGUE;
  var currentMode=root.getAttribute('data-ap-mode')||'off';
  function $all(sel,el){return [].slice.call((el||root).querySelectorAll(sel));}
  function post(url,body){
    return fetch(url,{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(body||{})}).then(function(r){
        return r.json().catch(function(){return{};}).then(function(d){return {ok:r.ok,data:d};});
      });
  }
  function flash(msg){
    $all('.ap-flash').forEach(function(t){t.textContent=msg||'';});
  }
  function setBusy(btn,on,label){
    if(!btn){return;}
    if(on){btn.setAttribute('data-ap-label',btn.textContent);
      btn.classList.add('ap-busy'); btn.disabled=true;
      if(label){btn.textContent=label;}}
    else{btn.classList.remove('ap-busy'); btn.disabled=false;
      var l=btn.getAttribute('data-ap-label'); if(l){btn.textContent=l;}}
  }
  // --- Soft in-place refresh ---------------------------------------------
  // Mode changes, executions, replans and manual runs all refresh the
  // mode region + activity card by swapping in the freshly rendered
  // fragments: no document reload, no scroll loss, no full repaint.
  var refreshing=false;
  function softRefresh(done){
    if(refreshing){if(done){done(false);} return;}
    refreshing=true;
    fetch(window.location.href).then(function(r){return r.text();}).then(function(text){
      var doc=new DOMParser().parseFromString(text,'text/html');
      var oldCount=root.querySelector('.ap-qcount');
      var oldN=oldCount?parseInt(oldCount.getAttribute('data-ap-qcount'),10):null;
      ['apModeRegion','apActivity'].forEach(function(id){
        var fresh=doc.getElementById(id), cur=document.getElementById(id);
        if(fresh&&cur){
          cur.classList.add('ap-swap-out');
          setTimeout(function(){
            var imp=document.importNode(fresh,true);
            imp.classList.add('ap-swap-in');
            cur.replaceWith(imp);
          },180);
        }
      });
      var freshRoot=doc.getElementById('apRoot');
      if(freshRoot){
        root.setAttribute('data-ap-roster',freshRoot.getAttribute('data-ap-roster')||'{}');
        root.setAttribute('data-ap-protected',freshRoot.getAttribute('data-ap-protected')||'[]');
        currentMode=freshRoot.getAttribute('data-ap-mode')||currentMode;
        root.setAttribute('data-ap-mode',currentMode);
        syncProtectedFromRoot();
      }
      setTimeout(function(){
        var nc=root.querySelector('.ap-qcount');
        if(nc&&oldN!==null&&parseInt(nc.getAttribute('data-ap-qcount'),10)!==oldN){
          nc.classList.add('ap-tick');
        }
        refreshing=false; if(done){done(true);}
      },300);
    }).catch(function(){refreshing=false; if(done){done(false);}});
  }
  // Targeted refresh: the page's own soft refresh swaps only the mode
  // region and the activity card from a fresh render of this page --
  // no document fetch of other pages, no reload. A call that lands
  // while a control action is already refreshing is dropped by
  // softRefresh and reported as a rejection so the refresh falls back
  // instead of claiming success.
  window.brPageRefresh = function(){
    return new Promise(function(resolve, reject){
      softRefresh(function(ok){
        if (ok === false) reject(new Error('autopilot refresh busy'));
        else resolve();
      });
    });
  };
  // --- Mode segmented control ---------------------------------------------
  // The mode POST only persists the mode (no plan build, no ESPN read),
  // so the switch flips in place instantly: segment, status view, and
  // the Auto arming animation all run off the optimistic update. When
  // the target view was not rendered (the page renders the off view
  // plus the active mode's view), the region soft-refreshes behind
  // the animation instead of reloading the page.
  function segEl(){return document.getElementById('apSeg');}
  function markSeg(m){
    var s=segEl(); if(!s){return;}
    $all('[data-ap-mode]',s).forEach(function(b){
      b.classList.toggle('ap-on',b.getAttribute('data-ap-mode')===m);});
  }
  function showView(m){
    $all('.ap-view').forEach(function(v){
      v.hidden=v.getAttribute('data-ap-view')!==m;});
    var nr=document.getElementById('apNextRun');
    if(nr){nr.hidden=(m==='off');}
  }
  function viewExists(m){
    return !!root.querySelector('.ap-view[data-ap-view="'+m+'"]');
  }
  function clearArming(){
    var s=segEl(), h=document.getElementById('apHero');
    if(s){s.classList.remove('ap-arming');}
    if(h){h.classList.remove('ap-arming');}
  }
  var modeBusy=false;
  function chooseMode(m){
    if(modeBusy||m===currentMode){return;}
    modeBusy=true;
    var prev=currentMode;
    currentMode=m; markSeg(m);
    if(m==='auto'){
      var s=segEl(), h=document.getElementById('apHero');
      if(s){s.classList.add('ap-arming');}
      if(h){h.classList.add('ap-arming');}
    }
    if(viewExists(m)){showView(m);}
    post(base+'/mode',{mode:m}).then(function(res){
      modeBusy=false;
      setTimeout(clearArming,560);
      if(!res.ok){
        currentMode=prev; markSeg(prev);
        if(viewExists(prev)){showView(prev);}
        flash('Could not change the mode. Try again.');
        return;
      }
      if(!viewExists(m)){softRefresh();}
    }).catch(function(){
      modeBusy=false; clearArming();
      currentMode=prev; markSeg(prev);
      if(viewExists(prev)){showView(prev);}
      flash('Could not change the mode. Try again.');
    });
  }
  // --- Pause / resume (in place: banner + every pause button) -------------
  function togglePause(btn){
    var target=btn.getAttribute('data-ap-pause')==='1';
    btn.disabled=true;
    post(base+'/settings',{paused:target}).then(function(res){
      btn.disabled=false;
      if(!res.ok){flash('Could not change the pause state.'); return;}
      var banner=document.getElementById('apPauseBanner');
      if(banner){banner.hidden=!target;}
      $all('[data-ap-pause]').forEach(function(b){
        b.setAttribute('data-ap-pause',target?'0':'1');
        b.textContent=target?(b.getAttribute('data-label-resume')||'Resume')
                            :(b.getAttribute('data-label-pause')||'Pause');
      });
    }).catch(function(){btn.disabled=false;});
  }
  // --- Queue: accept / dismiss ---------------------------------------------
  function runGroups(indexes, rows, btn){
    var queue=document.getElementById('apQueue');
    if(!queue||!indexes.length){return;}
    var planId=queue.getAttribute('data-plan-id');
    rows.forEach(function(r){r.classList.add('ap-running');
      $all('button',r).forEach(function(x){x.disabled=true;});
      // Ring sweeps in the outcome slot while the move really executes.
      var rout=r.querySelector('[data-ap-outcome]');
      if(rout){rout.hidden=false;rout.className='ap-status ap-st-queue';
        rout.innerHTML=__AP_RING_RUN__+'Running';}});
    setBusy(btn,true,'Running');
    post(base+'/execute',{plan_id:parseInt(planId,10),groups:indexes}).then(function(res){
      setBusy(btn,false);
      var result=(res.data&&res.data.result)||{};
      var byIndex={};
      (result.groups||[]).forEach(function(g){byIndex[g.index]=g;});
      var anyExecuted=false, anySettled=false;
      rows.forEach(function(r){
        r.classList.remove('ap-running');
        var g=byIndex[parseInt(r.getAttribute('data-ap-group'),10)];
        var out=r.querySelector('[data-ap-outcome]');
        if(!out||!g){
          $all('button',r).forEach(function(x){x.disabled=false;});
          if(out){out.hidden=true;out.innerHTML='';}
          return;
        }
        anySettled=true; out.hidden=false;
        if(g.outcome==='executed'||g.outcome==='already_applied'){
          anyExecuted=true;
          r.classList.add('ap-done');
          out.className='ap-status ap-st-ok';
          out.innerHTML=__AP_RING_DONE__+(g.outcome==='executed'?'Executed &middot; Verified':'Already in place');
        } else if(g.outcome==='skipped_locked'||g.outcome==='skipped_status'){
          // Not a failure: the move was overtaken by a kickoff or a
          // status change. Settle it quietly, no shake.
          r.classList.add('ap-done');
          out.className='ap-status ap-st-skip';
          out.textContent='Skipped: '+((g&&g.detail)||'The move no longer applies.');
        } else {
          r.classList.add('ap-failed','ap-shake');
          out.className='ap-status ap-st-fail';
          out.textContent='Failed: '+((g&&g.detail)||result.detail||'The move did not run.');
          setTimeout(function(){r.classList.remove('ap-shake');},350);
        }
      });
      if(result.status==='superseded'){
        flash('Your roster changed since this plan was built. Refreshing with a fresh plan.');
        setTimeout(function(){softRefresh();},700);
      } else if(result.status==='skipped'){
        flash('Those moves no longer apply (a game started or a status changed). Refreshing with a fresh plan.');
        setTimeout(function(){softRefresh();},700);
      } else if(anyExecuted){
        // Let the check draw + sweep play, then fade the fresh queue in.
        setTimeout(function(){softRefresh();},1150);
      } else if(!anySettled){
        rows.forEach(function(r){
          $all('button',r).forEach(function(x){x.disabled=false;});
          var fout=r.querySelector('[data-ap-outcome]');
          if(fout){fout.hidden=true;fout.innerHTML='';}});
        flash('The run did not complete. Try again.');
      }
    }).catch(function(){
      setBusy(btn,false);
      rows.forEach(function(r){r.classList.remove('ap-running');
        $all('button',r).forEach(function(x){x.disabled=false;});
        var fout=r.querySelector('[data-ap-outcome]');
        if(fout){fout.hidden=true;fout.innerHTML='';}});
      flash('The run did not complete. Try again.');
    });
  }
  // --- Run now ---------------------------------------------------------------
  function runNow(btn){
    setBusy(btn,true,'Running');
    post(base+'/run-now',{}).then(function(res){
      setBusy(btn,false);
      var d=res.data||{};
      if(!res.ok){flash(d.error||'The run did not complete.'); return;}
      if(d.status==='executed'){flash('Run complete. Moves executed and verified.');}
      else if(d.status==='queued'){flash('Plan built. Moves are waiting for your approval.');}
      else if(d.status==='no_moves'){flash('Run complete. Your lineup already matches the recommended lineup.');}
      else{flash('Run complete.');}
      softRefresh();
    }).catch(function(){
      setBusy(btn,false);
      flash('The run did not complete. Try again.');
    });
  }
  // --- Delegated clicks (survive soft-refresh fragment swaps) ---------------
  root.addEventListener('click',function(ev){
    var t=ev.target;
    var modeBtn=t.closest('[data-ap-mode]');
    if(modeBtn&&segEl()&&segEl().contains(modeBtn)){
      chooseMode(modeBtn.getAttribute('data-ap-mode')); return;
    }
    var pauseBtn=t.closest('[data-ap-pause]');
    if(pauseBtn){togglePause(pauseBtn); return;}
    var acceptBtn=t.closest('[data-ap-accept]');
    if(acceptBtn){
      var row=acceptBtn.closest('.ap-move'); if(!row){return;}
      runGroups([parseInt(row.getAttribute('data-ap-group'),10)],[row],acceptBtn);
      return;
    }
    var dismissBtn=t.closest('[data-ap-dismiss]');
    if(dismissBtn){
      var drow=dismissBtn.closest('.ap-move'); if(drow){drow.hidden=true;}
      flash('Move dismissed. It stays unexecuted; running the rest logs it as skipped.');
      return;
    }
    var cascadeAccept=t.closest('[data-ap-cascade-accept]');
    if(cascadeAccept){
      var cidA=cascadeAccept.getAttribute('data-ap-cascade-accept');
      setBusy(cascadeAccept,true,'Placing');
      post(base+'/cascade/'+cidA+'/accept',{}).then(function(res){
        setBusy(cascadeAccept,false);
        if(!res.ok){flash((res.data&&res.data.error)||'The claim could not be placed.'); return;}
        flash('Cascade step placed.');
        softRefresh();
      }).catch(function(){setBusy(cascadeAccept,false); flash('The claim could not be placed.');});
      return;
    }
    var cascadeSkip=t.closest('[data-ap-cascade-skip]');
    if(cascadeSkip){
      var cidS=cascadeSkip.getAttribute('data-ap-cascade-skip');
      post(base+'/cascade/'+cidS+'/skip',{}).then(function(res){
        if(!res.ok){flash('Could not skip that target.'); return;}
        flash('Target skipped. The next one is proposed.');
        softRefresh();
      }).catch(function(){flash('Could not skip that target.');});
      return;
    }
    var cascadeCancel=t.closest('[data-ap-cascade-cancel]');
    if(cascadeCancel){
      var cidC=cascadeCancel.getAttribute('data-ap-cascade-cancel');
      setBusy(cascadeCancel,true,'Cancelling');
      post(base+'/cascade/'+cidC+'/cancel-claim',{}).then(function(res){
        setBusy(cascadeCancel,false);
        if(!res.ok){flash((res.data&&res.data.error)||'The claim could not be cancelled.'); return;}
        flash('Claim cancelled.');
        softRefresh();
      }).catch(function(){setBusy(cascadeCancel,false); flash('The claim could not be cancelled.');});
      return;
    }
    var applyBtn=t.closest('#apApplyAllBtn');
    if(applyBtn){
      var aconf=document.getElementById('apApplyConfirm');
      if(aconf){aconf.hidden=false;}
      applyBtn.hidden=true;
      return;
    }
    var applyNo=t.closest('#apApplyNo');
    if(applyNo){
      var cconf=document.getElementById('apApplyConfirm');
      if(cconf){cconf.hidden=true;}
      var cbtn=document.getElementById('apApplyAllBtn');
      if(cbtn){cbtn.hidden=false;}
      return;
    }
    var applyYes=t.closest('#apApplyYes');
    if(applyYes){
      setBusy(applyYes,true,'Applying');
      post(base+'/settings/apply-all',{}).then(function(res){
        setBusy(applyYes,false);
        var yconf=document.getElementById('apApplyConfirm');
        if(yconf){yconf.hidden=true;}
        var ybtn=document.getElementById('apApplyAllBtn');
        if(ybtn){ybtn.hidden=false;}
        if(!res.ok){flash('Could not apply those guardrails. Try again.'); return;}
        var d=res.data||{}, n=d.updated||0, f=d.failed||0;
        var out=document.getElementById('apApplyResult');
        if(out){
          out.textContent=f>0
            ? 'Applied to '+n+' of '+(n+f)+' other leagues.'
            : 'Applied to '+n+' other league'+(n===1?'':'s')+'.';
        }
        if(d.plan_refreshed){softRefresh();}
      }).catch(function(){
        setBusy(applyYes,false);
        flash('Could not apply those guardrails. Try again.');
      });
      return;
    }
    if(t.closest('#apAcceptAll')){
      var queue=document.getElementById('apQueue'); if(!queue){return;}
      var rows=$all('.ap-move',queue).filter(function(r){return !r.hidden;});
      runGroups(rows.map(function(r){
        return parseInt(r.getAttribute('data-ap-group'),10);}),rows,t.closest('#apAcceptAll'));
      return;
    }
    if(t.closest('#apRunNow')){runNow(t.closest('#apRunNow')); return;}
    var replanBtn=t.closest('#apReplan');
    if(replanBtn){
      setBusy(replanBtn,true,'Rebuilding');
      post(base+'/replan',{}).then(function(res){
        if(res.ok){softRefresh(function(){setBusy(replanBtn,false);});}
        else{setBusy(replanBtn,false); flash('Could not rebuild the plan.');}
      }).catch(function(){setBusy(replanBtn,false);});
      return;
    }
  });
  // --- Delegated changes: guardrail switches + kill switch ------------------
  root.addEventListener('change',function(ev){
    var t=ev.target;
    if(t.id==='apKillSwitch'){
      post('/api/autopilot/kill-switch',{on:t.checked}).then(function(res){
        if(res.ok){
          var b=document.getElementById('apKillBanner');
          if(b){b.hidden=!t.checked;}
        } else {t.checked=!t.checked;}
      }).catch(function(){t.checked=!t.checked;});
      return;
    }
    if(t.hasAttribute&&t.hasAttribute('data-ap-setting')){
      var key=t.getAttribute('data-ap-setting'), body={}; body[key]=t.checked;
      post(base+'/settings',body).then(function(res){
        if(!res.ok){t.checked=!t.checked; flash('Could not save that setting.');}
        else if(res.data&&res.data.plan_refreshed){softRefresh();}
      }).catch(function(){t.checked=!t.checked;});
    }
    if(t.hasAttribute&&t.hasAttribute('data-ap-cap')){
      var capKey=t.getAttribute('data-ap-cap'), capBody={};
      var raw=(t.value||'').trim();
      capBody[capKey]=(raw==='')?null:parseInt(raw,10);
      if(raw!==''&&isNaN(capBody[capKey])){flash('Enter a whole dollar amount, or leave it blank.'); return;}
      post(base+'/settings',capBody).then(function(res){
        if(!res.ok){flash('Could not save that cap.');}
        else if(res.data&&res.data.plan_refreshed){softRefresh();}
      }).catch(function(){flash('Could not save that cap.');});
    }
  });
  // --- Protected players ------------------------------------------------------
  var roster={};
  var protectedIds=[];
  function syncProtectedFromRoot(){
    try{roster=JSON.parse(root.getAttribute('data-ap-roster')||'{}');}catch(e){roster={};}
    try{protectedIds=JSON.parse(root.getAttribute('data-ap-protected')||'[]');}catch(e){protectedIds=[];}
    renderProtected();
  }
  function renderProtected(){
    var chipsBox=document.getElementById('apProtectedChips');
    var rosterBox=document.getElementById('apRosterList');
    if(!chipsBox||!rosterBox){return;}
    chipsBox.innerHTML='';
    if(!protectedIds.length){
      chipsBox.innerHTML='<span class="ap-card-sub" style="margin:0">No protected players yet.</span>';
    }
    protectedIds.forEach(function(pid){
      var info=roster[String(pid)]||{};
      var chip=document.createElement('span'); chip.className='ap-chip';
      chip.textContent=(info.name||('Player '+pid))+' ';
      var x=document.createElement('button'); x.type='button'; x.textContent='\\u00d7';
      x.setAttribute('aria-label','Remove protection');
      x.addEventListener('click',function(){
        saveProtected(protectedIds.filter(function(p){return p!==pid;}));});
      chip.appendChild(x); chipsBox.appendChild(chip);
    });
    rosterBox.innerHTML='';
    Object.keys(roster).forEach(function(pid){
      if(protectedIds.indexOf(parseInt(pid,10))>=0){return;}
      var info=roster[pid];
      var b=document.createElement('button'); b.type='button';
      b.textContent='+ '+(info.name||('Player '+pid));
      b.addEventListener('click',function(){
        saveProtected(protectedIds.concat([parseInt(pid,10)]));});
      rosterBox.appendChild(b);
    });
  }
  function saveProtected(ids){
    post(base+'/settings',{protected_player_ids:ids}).then(function(res){
      if(res.ok){
        protectedIds=ids; renderProtected();
        if(res.data&&res.data.plan_refreshed){softRefresh();}
      }
      else{flash('Could not save the protected list.');}
    });
  }
  syncProtectedFromRoot();
})();
</script>
"""


def build_autopilot_body(platform: str, season: int, league_id: str,
                         ctx: dict | None = None,
                         data: dict | None = None) -> str:
    """Render the real Autopilot page from route-gathered state.

    ``data`` keys (all optional; the route fills them from the store,
    the plan builder, and a fresh roster read): settings, kill_switch,
    plan, plan_status, plan_error, roster (espn_writes entries),
    team_name, scoring_period, audit, other_leagues (count of the
    account's other usable leagues; drives the guardrails
    apply-to-all action).
    """
    ctx = ctx or {}
    data = data or {}
    league = ctx.get("league") or {}
    viewer = ctx.get("viewer") or {}
    league_name = str(data.get("league_name") or league.get("name") or "").strip()
    team_name = str(
        data.get("team_name") or viewer.get("viewer_team_name") or ""
    ).strip()
    settings: Dict[str, Any] = data.get("settings") or {}
    mode = str(settings.get("mode") or "off")
    paused = bool(settings.get("paused"))
    kill = bool(data.get("kill_switch"))
    plan: Optional[dict] = data.get("plan")
    plan_status = str(data.get("plan_status") or "")
    plan_error = data.get("plan_error")
    roster: List[dict] = data.get("roster") or []
    audit: List[dict] = data.get("audit") or []
    period = data.get("scoring_period") or (plan or {}).get("scoring_period")
    week_label = f"Week {int(period)}" if period else "this week"

    protected_ids = [int(p) for p in (settings.get("protected_player_ids") or [])]
    roster_map = {
        str(e["player_id"]): {
            "name": e.get("name") or f"Player {e['player_id']}",
            "pos": e.get("position") or "",
            "slot": e.get("slot"),
        }
        for e in roster
    }
    issues_by_canon: Dict[str, dict] = {}
    for issue in (plan or {}).get("issues") or []:
        if issue.get("pid") is not None:
            issues_by_canon[str(issue["pid"])] = issue

    e = html.escape
    swaps = (plan or {}).get("swaps") or []

    # --- Queue (Approve) ------------------------------------------------
    gaps = _reconciled_gaps(
        (plan or {}).get("coverage_gaps") or [],
        data.get("cascades") or [], period)
    gap_rows = _gap_rows(gaps)
    cascade_rows = _cascade_rows(data.get("cascades") or [], mode, period)
    if cascade_rows:
        cascade_rows = (
            '<p class="ap-card-sub" style="margin:12px 0 2px">'
            '<b style="color:var(--text)">Waiver cascade:</b> claims '
            "for the coverage gaps, worked one target per day "
            "until the spot is filled.</p>" + cascade_rows
        )
    queue_rows = ""
    for i, swap in enumerate(swaps):
        is_ir = swap.get("kind") == "ir"
        delta = swap.get("delta")
        delta_cls = "ap-delta" + (" ap-delta-neg" if (delta or 0) < 0 else "")
        title = _ir_title(swap) if is_ir else _swap_title(swap)
        delta_html = (
            "" if is_ir
            else f'<span class="{delta_cls}">{e(_fmt_delta(delta))}</span>'
        )
        queue_rows += f"""
      <div class="ap-move" data-ap-group="{i}">
        <span class="ap-sheen"><i></i></span>
        <div class="ap-move-top">
          <span class="ap-tag">{'IR' if is_ir else 'Lineup'}</span>
          <div class="ap-move-main">
            <div class="ap-move-title">{e(title)}</div>
            <div class="ap-move-why">{_swap_why(swap, issues_by_canon)}</div>
          </div>
        </div>
        <div class="ap-move-actions">
          {delta_html}
          <span class="ap-spacer"></span>
          <span class="ap-status ap-st-ok" data-ap-outcome hidden></span>
          <button class="ap-btn" type="button" data-ap-accept>Accept</button>
          <button class="ap-dismiss" type="button" data-ap-dismiss aria-label="Dismiss this move">&times;</button>
        </div>
      </div>"""
    plan_id_attr = f' data-plan-id="{int(plan["id"])}"' if plan and plan.get("id") else ""
    if plan_error:
        queue_inner = f"""
      <div class="ap-error"><b>Autopilot could not read your ESPN roster.</b><br>{e(str(plan_error))}</div>
      <div class="ap-actions">
        <button class="ap-btn ap-btn-ghost" type="button" id="apReplan">Try again</button>
        <span class="ap-flash" role="status"></span>
      </div>"""
    elif swaps:
        queue_inner = f"""
      <p class="ap-card-sub" style="margin-bottom:2px"><b style="color:var(--text)"><span class="ap-qcount" data-ap-qcount="{len(swaps)}">{len(swaps)}</span> lineup move{'s' if len(swaps) != 1 else ''} queued for {e(week_label)}.</b> Nothing runs until you accept it. Accept the moves you want, dismiss the ones you don't.</p>
      {queue_rows}{gap_rows}{cascade_rows}
      <div class="ap-actions">
        <button class="ap-btn" type="button" id="apAcceptAll">Accept all</button>
        <button class="ap-btn ap-btn-ghost" type="button" id="apReplan">Rebuild plan</button>
        <span class="ap-flash" role="status"></span>
      </div>"""
    elif gaps:
        queue_inner = f"""
      <div class="ap-quiet"><b>Your lineup matches the recommended optimal lineup for {e(week_label)}, but it has a hole Autopilot cannot fill from your roster.</b><br>No moves are queued. The gap and its pickup targets are below.</div>
      {gap_rows}{cascade_rows}
      <div class="ap-actions">
        <button class="ap-btn ap-btn-ghost" type="button" id="apReplan">Rebuild plan</button>
        <span class="ap-flash" role="status"></span>
      </div>"""
    else:
        queue_inner = f"""
      <div class="ap-quiet"><b>Your lineup already matches the recommended optimal lineup for {e(week_label)}.</b><br>No moves are queued. A fresh plan is built at the Thursday and Sunday checks, or rebuild one now.</div>
      {cascade_rows}
      <div class="ap-actions">
        <button class="ap-btn ap-btn-ghost" type="button" id="apReplan">Rebuild plan</button>
        <span class="ap-flash" role="status"></span>
      </div>"""
    queue_html = f'<div id="apQueue"{plan_id_attr}>{queue_inner}</div>'

    # --- Mode views -------------------------------------------------------
    seg = f"""
    <div class="ap-seg" id="apSeg" role="tablist" aria-label="Autopilot mode">
      <button type="button" data-ap-mode="off" role="tab" class="{'ap-on' if mode == 'off' else ''}">Off</button>
      <button type="button" data-ap-mode="approve" role="tab" class="{'ap-on' if mode == 'approve' else ''}">Approve</button>
      <button type="button" data-ap-mode="auto" role="tab" class="{'ap-on' if mode == 'auto' else ''}">Auto</button>
    </div>"""
    # Banners render in both states (hidden when inactive) so the page
    # JS can toggle them in place on pause / kill-switch changes
    # without a reload.
    banners = (
        '<div class="ap-banner ap-banner-warn" id="apKillBanner"'
        f'{" hidden" if not kill else ""}>Your account-wide Autopilot '
        "kill switch is on. Nothing plans or executes in any league until "
        "you turn it off below.</div>"
        '<div class="ap-banner ap-banner-warn" id="apPauseBanner"'
        f'{" hidden" if not paused else ""}>This league is paused. '
        "Plan runs and executions are halted until you resume.</div>"
    )
    off_view = f"""
      <div class="ap-view" data-ap-view="off"{'' if mode == 'off' else ' hidden'}>
        <div class="ap-quiet"><b>Autopilot is off for this league.</b><br>BR keeps making recommendations. Nothing is planned or executed. Switch to Approve to queue moves, or Auto to run them on schedule.</div>
      </div>"""
    next_run_label = str(data.get("next_run_label") or "")
    next_run_bar = ""
    if mode != "off" and next_run_label:
        next_run_bar = f"""
      <div class="ap-nextrun" id="apNextRun">
        <div>
          <div class="ap-autonext-lab">Next run</div>
          <div class="ap-nextrun-main">{e(next_run_label)}</div>
        </div>
        <button class="ap-btn ap-btn-ghost" type="button" id="apRunNow">Run now</button>
      </div>"""
    if mode == "approve":
        mode_view = f"""
      <div class="ap-view" data-ap-view="approve">{queue_html}
      </div>"""
    elif mode == "auto":
        auto_queue = ""
        if swaps:
            def _auto_row(swap):
                is_ir = swap.get("kind") == "ir"
                title = _ir_title(swap) if is_ir else _swap_title(swap)
                delta_html = (
                    "" if is_ir else
                    f'<span class="ap-delta{" ap-delta-neg" if (swap.get("delta") or 0) < 0 else ""}">'
                    f'{e(_fmt_delta(swap.get("delta")))}</span>'
                )
                return f"""
      <div class="ap-move">
        <div class="ap-move-top">
          <span class="ap-tag">{'IR' if is_ir else 'Lineup'}</span>
          <div class="ap-move-main">
            <div class="ap-move-title">{e(title)}</div>
            <div class="ap-move-why">{_swap_why(swap, issues_by_canon)}</div>
          </div>
          {delta_html}
        </div>
      </div>"""

            rows = "".join(_auto_row(swap) for swap in swaps)
            auto_queue = f"""
      <p class="ap-card-sub" style="margin:10px 0 2px"><b style="color:var(--text)">Queued for the next run:</b></p>{rows}"""
        if gaps:
            auto_queue += f"""
      <p class="ap-card-sub" style="margin:10px 0 2px"><b style="color:var(--text)">Coverage gaps the next run cannot fill:</b></p>{gap_rows}"""
        mode_view = f"""
      <div class="ap-view" data-ap-view="auto">
      <p class="ap-card-sub" style="margin-bottom:10px"><b style="color:var(--text)">Auto is on. Full autonomy, inside the guardrails below.</b> Plans execute on schedule with no approval step. You get a push and an email after every executed move.</p>
      <div class="ap-sumrow"><span>Lineup executions</span><b>Automatic, Thu and Sun runs</b></div>
      <div class="ap-sumrow"><span>Scope</span><b>{'Problem slots only' if settings.get('problem_slots_only') else 'Full optimal lineup'}</b></div>
      <div class="ap-sumrow"><span>Protected players</span><b>Never benched, never dropped</b></div>
      <div class="ap-sumrow"><span>Notifications</span><b>Push and email, after every move</b></div>
      <div class="ap-sumrow"><span>Waivers</span><b>{'On: coverage gaps and starter upgrades (past the x1.05 bar) cascade on every run' if settings.get('waivers_enabled') else 'Off. Autopilot cannot place claims or pickups. Turn on Waivers in the guardrails to include them.'}</b></div>
      {auto_queue}{cascade_rows}
      <div class="ap-actions">
        <button class="ap-btn ap-btn-ghost" type="button" data-ap-pause="{'0' if paused else '1'}" data-label-pause="Pause Autopilot" data-label-resume="Resume Autopilot">{'Resume Autopilot' if paused else 'Pause Autopilot'}</button>
        <span class="ap-flash" role="status"></span>
      </div>
      </div>"""
    else:
        mode_view = ""

    hero_sub = (
        "Runs the lineup moves BR already recommends, on your ESPN account, "
        "inside the guardrails you set below. Every write is verified by "
        "re-reading your roster."
    )
    context_line = " &middot; ".join(
        x for x in [e(league_name), e(team_name), e(week_label)] if x
    )
    hero = f"""
  <section class="ap-card ap-hero" id="apHero" aria-label="Autopilot">
    <div class="ap-hero-head">
      <div style="flex:1;min-width:220px">
        <h2 class="ap-hero-title">Autopilot<span class="nav-pro-badge">PRO</span></h2>
        <p class="ap-hero-sub">{hero_sub}</p>
        {f'<p class="ap-hero-sub">{context_line}</p>' if context_line else ''}
      </div>
      <span class="ap-pill"><span class="ap-dot"></span>ESPN: writes proven</span>
    </div>
    <div id="apModeRegion">
    {banners}
    {seg}
    {next_run_bar}
    {off_view}
    {mode_view}
    </div>
  </section>"""

    # --- Guardrails ---------------------------------------------------------
    def switch(key, checked, label):
        return (
            f'<label class="otc-pill-switch"><input type="checkbox" '
            f'data-ap-setting="{key}"{" checked" if checked else ""} '
            f'aria-label="{e(label)}"><span class="otc-pill-track"></span></label>'
        )

    pause_btn = (
        '<button class="ap-btn ap-btn-ghost" type="button" data-ap-pause="0" '
        'data-label-pause="Pause" data-label-resume="Resume">Resume</button>'
        if paused else
        '<button class="ap-btn ap-btn-ghost" type="button" data-ap-pause="1" '
        'data-label-pause="Pause" data-label-resume="Resume">Pause</button>'
    )
    # Apply to all: copies this league's guardrail values to the
    # account's other usable leagues (the count comes from the route;
    # zero renders nothing, exactly like every other Autopilot
    # surface on a league that cannot use it).
    other_count = 0
    try:
        other_count = int(data.get("other_leagues") or 0)
    except (TypeError, ValueError):
        other_count = 0
    apply_all = ""
    if other_count >= 1:
        other_noun = "league" if other_count == 1 else "leagues"
        apply_all = f"""
    <div id="apApplyAll">
      <div class="ap-rowline"><div class="ap-lab">Apply to all my leagues<small>Copy the guardrails above to your other Autopilot leagues. Protected players, pause, and mode stay per league.</small></div>
        <span class="ap-ctl"><button class="ap-btn ap-btn-ghost" type="button" id="apApplyAllBtn">Apply to all my leagues</button></span></div>
      <div class="ap-apply-confirm" id="apApplyConfirm" hidden>
        <p class="ap-card-sub" style="margin:0 0 8px">Apply to your other {other_count} {other_noun}?</p>
        <div style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
          <button class="ap-btn" type="button" id="apApplyYes">Apply</button>
          <button class="ap-btn ap-btn-ghost" type="button" id="apApplyNo">Cancel</button>
        </div>
      </div>
      <p class="ap-flash ap-apply-result" id="apApplyResult" role="status"></p>
    </div>"""
    guardrails = f"""
  <section class="ap-card" aria-label="Guardrails">
    <h2 class="ap-h2">Guardrails</h2>
    <p class="ap-card-sub">Hard rules, checked again at execution time.</p>
    <div class="ap-rowline"><div class="ap-lab">Lineups<small>Autopilot may set your starting lineup</small></div>
      <span class="ap-ctl">{switch('lineups_enabled', settings.get('lineups_enabled', True), 'Lineups on')}</span></div>
    <div class="ap-rowline"><div class="ap-lab">Waivers<small>Claims for coverage gaps, filed Tuesday nights and cascaded daily until the spot is filled</small></div>
      <span class="ap-ctl">{switch('waivers_enabled', settings.get('waivers_enabled', False), 'Waivers on')}</span></div>
    <div class="ap-rowline"><div class="ap-lab">FAAB cap per claim<small>FAAB leagues only. Blank means no cap beyond your budget</small></div>
      <span class="ap-ctl"><span class="ap-faab"><span aria-hidden="true">$</span><input class="ap-faab-input" type="number" min="0" step="1" data-ap-cap="faab_cap_per_claim" value="{e(str(settings.get('faab_cap_per_claim'))) if settings.get('faab_cap_per_claim') is not None else ''}" aria-label="FAAB cap per claim"></span></span></div>
    <div class="ap-rowline"><div class="ap-lab">FAAB cap per week<small>FAAB leagues only. Blank means no weekly cap</small></div>
      <span class="ap-ctl"><span class="ap-faab"><span aria-hidden="true">$</span><input class="ap-faab-input" type="number" min="0" step="1" data-ap-cap="faab_cap_per_week" value="{e(str(settings.get('faab_cap_per_week'))) if settings.get('faab_cap_per_week') is not None else ''}" aria-label="FAAB cap per week"></span></span></div>
    <div class="ap-rowline"><div class="ap-lab">Problem slots only<small>In Auto, fix only empty, bye, or injured starters</small></div>
      <span class="ap-ctl">{switch('problem_slots_only', settings.get('problem_slots_only', False), 'Problem slots only on')}</span></div>
    <div class="ap-rowline"><div class="ap-lab">Notifications: push<small>After every executed or failed move</small></div>
      <span class="ap-ctl">{switch('notify_push', settings.get('notify_push', True), 'Push notifications on')}</span></div>
    <div class="ap-rowline"><div class="ap-lab">Notifications: email<small>After every executed or failed move</small></div>
      <span class="ap-ctl">{switch('notify_email', settings.get('notify_email', True), 'Email notifications on')}</span></div>
    <div class="ap-rowline"><div class="ap-lab">Pause this league<small>Halts plan runs and executions here until you resume</small></div>
      <span class="ap-ctl">{pause_btn}</span></div>
    <div class="ap-rowline"><div class="ap-lab">Kill switch: all leagues<small>Stops Autopilot everywhere on your account at once</small></div>
      <span class="ap-ctl"><label class="otc-pill-switch"><input type="checkbox" id="apKillSwitch"{" checked" if kill else ""} aria-label="Account-wide Autopilot kill switch"><span class="otc-pill-track"></span></label></span></div>{apply_all}
    <div style="margin-top:14px">
      <div style="font-size:13.5px;font-weight:700;color:var(--text)">Protected players</div>
      <p class="ap-card-sub" style="margin-top:2px">A protected player is never benched by a plan and never dropped, in any mode.</p>
      <div class="ap-chips" id="apProtectedChips"></div>
      <p class="ap-card-sub" style="margin:12px 0 0">Tap a roster player to protect him:</p>
      <div class="ap-roster" id="apRosterList"></div>
    </div>
    <p class="ap-note">Waiver claims only ever target the ranked list on a coverage gap, and a protected player is never the drop. Autopilot never makes trades.</p>
  </section>"""

    # --- Schedule + activity --------------------------------------------------
    log_rows = ""
    for row in audit[:12]:
        action = str(row.get("action") or "")
        label, cls = _AUDIT_LABEL.get(action, (action.title(), "ap-st-queue"))
        name = row.get("player_name") or ""
        detail = row.get("detail") or ""
        main = e(f"{name}: {detail}" if name and detail else (detail or name))
        bits = []
        if row.get("mode"):
            bits.append(f"{row['mode']} mode")
        if row.get("verification"):
            bits.append(e(str(row["verification"])))
        if row.get("created_at"):
            bits.append(e(_fmt_time(row["created_at"])))
        small = " &middot; ".join(bits)
        log_rows += f"""
        <div class="ap-log">
          {_audit_icon(action)}
          <div class="ap-log-main">{main}{f'<small>{small}</small>' if small else ''}</div>
          <span class="ap-status {cls}">{label}</span>
        </div>"""
    if not log_rows:
        log_rows = (
            '<p class="ap-card-sub" style="margin:0">Nothing yet. Plans, '
            "executions, and skips will land here.</p>"
        )
    schedule = f"""
  <section class="ap-card" id="apActivity" aria-label="Schedule and activity">
    <div class="ap-grid2">
      <div>
        <h2 class="ap-h2">Next runs</h2>
        <p class="ap-card-sub">Eastern time. In Approve, runs queue moves for your tap. In Auto, runs execute.</p>
        <div class="ap-run"><span class="ap-when">Tuesday</span><span class="ap-what"><b>Waiver claims.</b> Evening pass files claims for coverage gaps; a claim that misses cascades to the next target on the following evenings.</span></div>
        <div class="ap-run"><span class="ap-when">Thursday</span><span class="ap-what"><b>Lineup check.</b> Evening pass before the week's first games.</span></div>
        <div class="ap-run"><span class="ap-when">Sunday</span><span class="ap-what"><b>Final check, 12:30 PM.</b> Late inactives, then lineups lock.</span></div>
      </div>
      <div>
        <h2 class="ap-h2">Activity</h2>
        <p class="ap-card-sub">Audit log. Every planned, executed, and skipped move lands here.</p>
        {log_rows}
      </div>
    </div>
  </section>"""

    # Return context (league chooser, 2026-12-21): when this page was
    # opened for another league via the Autopilot-only chooser, a back
    # link to the origin league sits above the hero.
    return_league = data.get("return_league") or {}
    back_link = ""
    if return_league.get("league_id"):
        _ret_name = str(return_league.get("name") or "").strip()
        _ret_label = f"Back to {_ret_name}" if _ret_name else "Back to league"
        back_link = (
            f'<p class="ap-back"><a href="/{e(str(return_league["platform"]))}'
            f'/{int(return_league["season"])}/{e(str(return_league["league_id"]))}'
            f'/dashboard">&#8249; {e(_ret_label)}</a></p>'
        )

    roster_json = html.escape(json.dumps(roster_map), quote=True)
    protected_json = html.escape(json.dumps(protected_ids), quote=True)
    js = (_JS.replace("__AP_CHECK__", json.dumps(_CHECK_SVG))
             .replace("__AP_RING_RUN__", json.dumps(_RING_RUNNING_SVG))
             .replace("__AP_RING_DONE__", json.dumps(_RING_DONE_SVG)))
    body = f"""
<div class="ap-wrap" id="apRoot" data-ap-platform="{e(str(platform))}" data-ap-season="{int(season)}" data-ap-league="{e(str(league_id))}" data-ap-mode="{e(mode)}" data-ap-roster="{roster_json}" data-ap-protected="{protected_json}">
<style>{_CSS}</style>
{back_link}
{hero}
{guardrails}
{schedule}
</div>
{js}
"""
    return body
