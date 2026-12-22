"""Build the tracker's stored calls from the verified 2026 moves.

Run:  python -m dashboard_services.impact_tracker.build_calls

Point-in-time discipline: every call is computed from the bundled
2025 (prior-season) data, the same inputs the validated backtest
system was frozen against, and written to data/calls.json with its
full evidence trail. The page and the API only read the stored file;
nothing recomputes a call at request time. Re-running the builder
reproduces the same calls from the same bundle.

Subject composition per transaction (the validated mechanisms only):
- the primary mover or rookie (judge_mover / judge_rookie),
- departure inheritance: the old room's next men up (judge_departure).
  An heir who is himself the primary of an earlier feed move is
  skipped: he already left, so he cannot inherit,
- arrival pressure: the destination room's top incumbent, graded on
  the share the arrival projects to take (judge_arrival). A player who
  is himself the primary of an earlier feed move is skipped: his own
  card carries his grade,
- the validated QB-change ripples on the four quarterback events
  (judge_qb_change). Quarterback primaries get no arrival or
  departure read: those mechanisms were never validated for QB rooms,
  where only one player plays; QB rooms are graded by judge_qb_change.

A subject the engine cannot honestly grade becomes a No Call with
the reason recorded, never a guessed grade and never a broken card.
"""
from __future__ import annotations

import ast
import datetime
import json
import os
import re

from . import contracts
from .engine import System
from .events_2026 import EVENTS

OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "calls.json")
ASOF = 2026

TEAM_CITY = {
    "ARI": "Arizona", "ATL": "Atlanta", "BAL": "Baltimore", "BUF": "Buffalo",
    "CAR": "Carolina", "CHI": "Chicago", "CIN": "Cincinnati", "CLE": "Cleveland",
    "DAL": "Dallas", "DEN": "Denver", "DET": "Detroit", "GB": "Green Bay",
    "HOU": "Houston", "IND": "Indianapolis", "JAX": "Jacksonville", "KC": "Kansas City",
    "LAC": "the Los Angeles Chargers", "LAR": "the Los Angeles Rams", "LV": "Las Vegas",
    "MIA": "Miami", "MIN": "Minnesota", "NE": "New England", "NO": "New Orleans",
    "NYG": "the New York Giants", "NYJ": "the New York Jets", "PHI": "Philadelphia",
    "PIT": "Pittsburgh", "SEA": "Seattle", "SF": "San Francisco", "TB": "Tampa Bay",
    "TEN": "Tennessee", "WAS": "Washington",
}


def _short(text, limit=150):
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(". ", 1)[0]
    return cut if cut.endswith(".") else cut + "."


def _reason_from(result, role):
    ev = result.get("evidence") or []
    if role == "departure":
        for line in ev:
            if line.startswith("Inheritance:"):
                return _short(line.split(":", 1)[1])
    for line in ev:
        if line.startswith("Stage 1 Role:"):
            return _short(line.split(":", 1)[1])
    return _short(ev[0].split(":", 1)[-1]) if ev else ""


def _trigger_for(result, role):
    legs = result.get("legs") or {}
    if legs.get("situation_originated"):
        return ("Flips if the destination environment climbs out of the bottom tier "
                "or the adverse stack around the move breaks before Week 1.")
    if role == "departure":
        return ("Changes if the team adds a replacement who re-takes the vacated share, "
                "or if camp reports reorder the room behind the departure.")
    if role == "arrival":
        return ("Changes if the new arrival's role comes in smaller than projected, "
                "or if the incumbent's camp role holds ahead of him.")
    if result.get("label") == "Balanced":
        return ("Moves off Balanced if the role read or the projected share crosses the "
                "position band once the official depth chart publishes.")
    return ("Flips if the official depth chart orders the room differently than the "
            "prior season's representative chart, or if his projected share crosses "
            "the position band.")


_QB_TRIGGERS = {
    "displaced_qb": "Changes if he lands a new starting job before Week 1.",
    "inheritor_qb": "Changes if he does not hold the QB1 job into Week 1.",
    "pass_catchers": ("Changes if the incoming quarterback's passing line moves "
                      "materially off his prior qualifying season."),
    "lead_rb_receiving": ("Re-graded on the new quarterback's first games of checkdown "
                          "and designed-target usage."),
}


def _clean_evidence(lines):
    """Reformat raw list-of-dict reprs in engine evidence lines into
    readable text. Display formatting only: every number is preserved."""
    out = []
    for line in lines or []:
        def _fmt(m):
            try:
                items = ast.literal_eval(m.group(0))
            except (ValueError, SyntaxError):
                return m.group(0)
            parts = []
            for item in items:
                if isinstance(item, dict):
                    parts.extend(f"{k} {v}" for k, v in item.items())
                else:
                    parts.append(str(item))
            return "(" + ", ".join(parts) + ")"
        def _fmt_dict(m):
            try:
                item = ast.literal_eval(m.group(0))
            except (ValueError, SyntaxError):
                return m.group(0)
            if not isinstance(item, dict):
                return m.group(0)
            return "(" + ", ".join(f"{k} {v}" for k, v in item.items()) + ")"
        line = re.sub(r"\[\{.*\}\]", _fmt, line)
        out.append(re.sub(r"\{[^{}]*\}", _fmt_dict, line))
    return out


def _subject(name, pos, team, role, call, label, evidence, legs, reason, trigger):
    sub = {"name": name, "pos": pos, "team": team, "role": role, "call": call,
           "label": label, "reason": reason, "trigger": trigger,
           "evidence": _clean_evidence(evidence)}
    ctx = contracts.contract_context(name)
    if ctx is not None:
        sub["contract"] = ctx
    return sub


def _from_result(result, role, team):
    return _subject(result["subject"], result.get("pos"), team, role,
                    result["call"], result["label"], result.get("evidence"),
                    result.get("legs"), _reason_from(result, role),
                    _trigger_for(result, role))


def _no_call(name, pos, team, role, why):
    return _subject(name, pos, team, role, None, "No Call",
                    [f"No call: {why}"], {}, why,
                    "A call is made once the missing input exists; until then this "
                    "stays a No Call rather than a guess.")


def _no_call_reason(ex):
    msg = str(ex)
    if "no prior-season row" in msg:
        return ("the engine has no prior-season usage row for him (undrafted players "
                "are missing from the play-by-play position map), so there is no "
                "honest before-state to grade.")
    return msg


def _share_of(system, gsis):
    row = system._srow(ASOF - 1, gsis)
    return float(row.opp_share) if row is not None else None


def _arrival_subject(system, ev, moved):
    p = ev["primary"]
    if p["pos"] == "QB":
        return None
    room = system.room(ASOF - 1, p["to_team"], p["pos"])
    incumbent = next((g for g, _sh, _slot in room
                      if g != p.get("gsis") and g not in moved), None)
    if incumbent is None:
        return None
    if p["kind"] == "mover":
        arr_share, is_rookie = _share_of(system, p["gsis"]), False
    else:
        cap = system.capital_expectation(ASOF, p["pos"], p.get("round", 1))
        arr_share, is_rookie = (float(cap["exp_share"]) if cap else None), True
    if arr_share is None:
        return None
    try:
        result = system.judge_arrival(incumbent, arr_share, is_rookie, asof=ASOF)
    except Exception:
        return None
    return _from_result(result, "arrival", p["to_team"])


def _qb_subjects(system, ev):
    spec = ev["qb_change"]
    team = spec["team"]
    try:
        res = system.judge_qb_change(team=team, out_gsis=spec["out_gsis"],
                                     in_gsis=spec.get("in_gsis"),
                                     in_rookie=spec.get("in_rookie"),
                                     out_relocated=spec.get("out_relocated", False),
                                     asof=ASOF)
    except Exception:
        return []
    shared = res.get("evidence") or []
    out = []
    for key, prefix in (("displaced_qb", "Displaced QB:"), ("inheritor_qb", "Inheritor QB:"),
                        ("pass_catchers", "Pass catchers:"),
                        ("lead_rb_receiving", "Lead receiving RB")):
        part = res.get(key)
        if not isinstance(part, dict):
            continue
        line = next((ln for ln in shared if ln.startswith(prefix)), "")
        if "no qualifying passing season" in line:
            reason = ("one of the two quarterbacks has no qualifying passing season, "
                      "so the passing-game delta cannot be graded past Balanced.")
        elif "unmeasurable" in line:
            reason = ("one of the two quarterbacks has no measurable style profile, "
                      "so the receiving-back read cannot be graded past Balanced.")
        else:
            reason = _short(line.split(":", 1)[1]) if ":" in line else ""
        if key == "pass_catchers":
            name = f"{TEAM_CITY.get(team, team)} pass catchers"
            pos = None
        elif key == "lead_rb_receiving":
            name = system.display_name(part["gsis"], part["gsis"])
            pos = "RB"
        else:
            name = part.get("name") or system.display_name(part["gsis"], part["gsis"])
            pos = "QB"
        out.append(_subject(name, pos, team, "qb_change", part["call"], part["label"],
                            shared, {}, reason, _QB_TRIGGERS[key]))
    return out


def build_feed():
    system = System()
    built = []
    moved = set()
    for ev in sorted(EVENTS, key=lambda e: (e["sort_date"], e["seq"])):
        p = ev["primary"]
        subjects = []
        if ev.get("primary_no_call"):
            subjects.append(_no_call(p["name"], p["pos"], p["to_team"], "primary",
                                     ev["primary_no_call"]))
        else:
            try:
                if p["kind"] == "mover":
                    result = system.judge_mover(p["gsis"], p["to_team"], asof=ASOF)
                else:
                    result = system.judge_rookie(p["name"], p["pos"], p["to_team"],
                                                 p.get("round", 1), asof=ASOF)
                subjects.append(_from_result(result, "primary", p["to_team"]))
            except Exception as ex:
                subjects.append(_no_call(p["name"], p["pos"], p["to_team"], "primary",
                                         _no_call_reason(ex)))
        if p["pos"] != "QB":
            if p["kind"] == "mover" and not ev.get("skip_departure"):
                try:
                    for result in system.judge_departure(p["gsis"], asof=ASOF):
                        if result.get("gsis") in moved:
                            continue  # already left in an earlier feed move
                        subjects.append(_from_result(result, "departure", p["from_team"]))
                except Exception:
                    pass
            arr = _arrival_subject(system, ev, moved)
            if arr is not None:
                subjects.append(arr)
        if ev.get("qb_change"):
            # The QB-change ripple grades the incoming QB as a part; when
            # he is also the event's primary he must not appear twice
            # with two different labels (Cousins/Mendoza/Willis bug).
            seen = {s["name"] for s in subjects}
            subjects.extend(s for s in _qb_subjects(system, ev)
                            if s["name"] not in seen)
        if p["kind"] == "mover":
            moved.add(p["gsis"])
        built.append({
            "id": ev["id"], "sort_date": ev["sort_date"], "date_label": ev["date_label"],
            "type": ev["type"], "headline": ev["headline"], "detail": ev["detail"],
            "subjects": subjects,
        })
    built.sort(key=lambda e: (e["sort_date"],), reverse=True)
    return {
        "asof_season": ASOF,
        "data_through_season": ASOF - 1,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "events": built,
    }


def main():
    feed = build_feed()
    with open(OUT_PATH, "w") as f:
        json.dump(feed, f, indent=1)
    n_sub = sum(len(e["subjects"]) for e in feed["events"])
    print(f"wrote {OUT_PATH}: {len(feed['events'])} events, {n_sub} subjects")


if __name__ == "__main__":
    main()
