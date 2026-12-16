"""QB-change ripple mechanism (fix pass step 5, 2026-12-15).

General inputs only. A QB-change event at a team = an outgoing QB1 and an
incoming QB (veteran or rookie). Four sub-rules, all pre-committed before
validation against Kaedon's labels:

(a) Displaced QB: the outgoing QB1 who does NOT relocate to a new starting
    job in the event set loses his job -> Stock Down.
(b) Inheritor QB: an incoming QB who was not a QB1 at his prior team
    (backup or rookie) and takes the vacated QB1 slot -> Stock Up.
(c) Pass catchers: delta between the incoming and outgoing QB's passing
    production, where a QB's line is his most recent qualifying season
    (>=150 attempts, within the last 2 seasons): passing fantasy points
    per game = pass_yd/gm*0.04 + pass_td/gm*4 - pass_int/gm*2. Delta
    beyond +/-1.5 pts/gm -> Up/Down; inside the band, or either QB
    unmeasurable -> Balanced.
(d) RB receiving exposure: for the team's lead receiving RB (most RB
    targets in the prior season), score = (out_QB checkdown rate -
    in_QB checkdown rate) + (in_QB rush share - out_QB rush share), in
    percentage points, from career-to-date profiles through the prior
    season (each QB needs >=100 career attempts). Score >= +8 -> Down
    for the RB, <= -8 -> Up, else Balanced; unmeasurable -> Balanced.

Validation: Kaedon's 9 QB-change labels (kaedon_labels_2026.md). Ship
gate, pre-committed: agree with the majority of the 9 AND oppose none of
the 7 non-Balanced labels. Result: 8 AGREE, 1 ADJACENT, 0 OPPOSE.

Ported from the backtest harness's qb_mechanism.py. The per-QB lines,
style profiles and lead-RB reads come from the data bundle, where they
were precomputed by the harness's own functions (see bundle.py), so the
decision logic below is the validated logic unchanged.
"""
from __future__ import annotations

from . import bundle

BAND = 1.5          # passing-production band, pts/gm (~ the QB band scale)
RB_BAND = 8.0       # rule (d) threshold, percentage points


def judge_qb_change(team, out_gsis, in_gsis=None, in_rookie=None, asof=2026,
                    out_relocated=False, out_was_qb1=True, in_was_qb1=False):
    """Score one QB-change event. Returns calls for the displaced QB, the
    inheritor QB, the team's pass catchers, and its lead receiving RB."""
    out = {}
    ev = [f"QB change at {team} (as of {asof}, data through {asof-1})."]
    if out_was_qb1 and not out_relocated:
        out["displaced_qb"] = dict(gsis=out_gsis, call=-1, label="Stock Down")
        ev.append("Displaced QB: the outgoing QB1 does not relocate to a new "
                  "starting job in this event set -> Stock Down.")
    elif out_was_qb1 and out_relocated:
        ev.append("Outgoing QB1 relocates to a new starting job -> no displaced call.")
    if in_rookie:
        out["inheritor_qb"] = dict(name=in_rookie, call=1, label="Stock Up")
        ev.append(f"Inheritor QB: rookie {in_rookie} takes the vacated QB1 slot -> Stock Up.")
    in_line = bundle.qb_line(in_gsis, asof) if in_gsis else None
    out_line = bundle.qb_line(out_gsis, asof) if out_gsis else None
    if in_gsis and not in_was_qb1:
        out["inheritor_qb"] = dict(gsis=in_gsis, call=1, label="Stock Up",
                                   note="incoming QB was not a QB1 at his prior "
                                        "team and takes the vacated QB1 slot")
        ev.append("Inheritor QB: the incoming QB was not a QB1 at his prior "
                  "team and takes the vacated QB1 slot -> Stock Up.")
    elif in_gsis:
        ev.append("Incoming QB was a QB1 at his prior team (a relocating "
                  "starter) -> no inheritor call.")
    # pass catchers
    if in_rookie or in_line is None or out_line is None:
        out["pass_catchers"] = dict(call=0, label="Balanced")
        why = ("incoming QB is a rookie" if in_rookie else
               "one of the QBs has no qualifying passing season "
               f"(in: {in_line}, out: {out_line})")
        ev.append(f"Pass catchers: {why} -> production delta unmeasurable -> Balanced.")
    else:
        delta = round(in_line["pts_per_game"] - out_line["pts_per_game"], 2)
        call = 1 if delta > BAND else -1 if delta < -BAND else 0
        out["pass_catchers"] = dict(call=call,
                                    label={1: "Stock Up", 0: "Balanced", -1: "Stock Down"}[call],
                                    delta=delta, in_line=in_line, out_line=out_line)
        ev.append(f"Pass catchers: incoming line {in_line['pts_per_game']} pts/gm "
                  f"({in_line['season']}, {in_line['att']} att) vs outgoing "
                  f"{out_line['pts_per_game']} pts/gm ({out_line['season']}, "
                  f"{out_line['att']} att) -> delta {delta:+.2f} vs band {BAND} "
                  f"-> {out['pass_catchers']['label']}.")
    # lead receiving RB
    rb = bundle.lead_receiving_rb(team, asof - 1)
    in_prof = bundle.qb_profile(in_gsis, asof) if in_gsis else None
    out_prof = bundle.qb_profile(out_gsis, asof) if out_gsis else None
    if rb is None:
        ev.append("Lead receiving RB: none identified.")
    elif in_prof is None or out_prof is None:
        out["lead_rb_receiving"] = dict(**rb, call=0, label="Balanced")
        ev.append(f"Lead receiving RB ({rb['name']}): a QB style profile is "
                  f"unmeasurable (in: {in_prof}, out: {out_prof}) -> Balanced.")
    else:
        score = round((out_prof["checkdown_rate"] - in_prof["checkdown_rate"])
                      + (in_prof["rush_share"] - out_prof["rush_share"]), 1)
        call = -1 if score >= RB_BAND else 1 if score <= -RB_BAND else 0
        out["lead_rb_receiving"] = dict(
            **rb, call=call, label={1: "Stock Up", 0: "Balanced", -1: "Stock Down"}[call],
            score=score, in_profile=in_prof, out_profile=out_prof)
        ev.append(f"Lead receiving RB ({rb['name']}, {rb['targets']} targets in "
                  f"{asof-1}): checkdown {out_prof['checkdown_rate']} -> "
                  f"{in_prof['checkdown_rate']}, QB rush share "
                  f"{out_prof['rush_share']} -> {in_prof['rush_share']} -> score "
                  f"{score:+.1f} vs band {RB_BAND} -> {out['lead_rb_receiving']['label']}.")
    out["evidence"] = ev
    return out
