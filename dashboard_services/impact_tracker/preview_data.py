"""Mock-data events for the Impact Tracker admin preview.

These events exist only so the site owner can test the real tracker
page outside NFL offseason mode, populated the way the approved
Impact Tracker mock is populated: the mock's own sample transactions
and verdicts (Walker to Kansas City, Love drafted by Arizona, Lemon
drafted by Philadelphia, Allgeier signs with Arizona), plus one
immaterial depth signing for the No Call state. They are served ONLY
on the admin preview path (see app.py). They are never written to
data/calls.json, never served to the public, and never appear once
the tracker is live in offseason mode.

Labels use the shipped taxonomy only (Stock Up / Stock Down /
Balanced / No Call), directional only, no numeric value deltas.
Every subject's evidence starts with the preview marker.
"""
from __future__ import annotations

import copy

_MARK = "PREVIEW MOCK DATA: sample scenario from the approved mock, for page testing only."
_TRIGGER = "Preview data only. The stored feed's own calls sit below these cards."


def _sub(name, pos, team, role, call, label, reason, evidence):
    return {
        "name": name, "pos": pos, "team": team, "role": role,
        "call": call, "label": label, "reason": reason,
        "trigger": _TRIGGER, "evidence": [_MARK] + evidence,
    }


_DUMMY_EVENTS = [
    {
        "id": "preview-mock-love",
        "sort_date": "2026-04-24",
        "date_label": "Apr 24",
        "type": "Draft pick",
        "headline": "Jeremiyah Love drafted by Arizona",
        "detail": (
            "Notre Dame to Arizona Cardinals. Pick 1.03 in the NFL Draft, "
            "prospect grade 91.4. The top graded back in the class lands "
            "in a bad spot for a back specifically: poor run blocking on "
            "a low-scoring team whose trailing scripts cut rushing "
            "volume. The talent is not the question, the situation is."
        ),
        "subjects": [
            _sub("Jeremiyah Love", "RB", "ARI", "primary", -1, "Stock Down",
                 "Stock down on the landing spot, not the player: poor run "
                 "blocking and a low-scoring team whose trailing scripts cut "
                 "carries, even as the lead role and the capital point up.",
                 ["Stage 1 Role: lead back, the 1A, with Benson as the complement.",
                  "Capital: pick 1.03 backs the role instead of fighting it.",
                  "Situation: poor run blocking, including between the tackles "
                  "where his carry profile lives; scripts and scoring cap him."]),
            _sub("Trey Benson", "RB", "ARI", "arrival", -1, "Stock Down",
                 "The drafted back is his replacement, not his partner.",
                 ["Stage 1 Role: complement behind Jeremiyah Love."]),
            _sub("Tyler Allgeier", "RB", "ARI", "arrival", -1, "Stock Down",
                 "Drafting Love at 1.03 ends that split before it starts: he "
                 "opens as the third back in the room he just joined.",
                 ["Signed in March to split the backfield with Benson."]),
            _sub("Kyler Murray", "QB", "ARI", "arrival", 0, "Balanced",
                 "A real run threat helps the offense; play-action volume "
                 "does not change his own outlook.",
                 ["Stage 1 Role: QB1, unchanged by a running back pick."]),
        ],
    },
    {
        "id": "preview-mock-lemon",
        "sort_date": "2026-04-24",
        "date_label": "Apr 24",
        "type": "Draft pick",
        "headline": "Makai Lemon drafted by Philadelphia",
        "detail": (
            "USC to Philadelphia Eagles. Pick 1.24 in the NFL Draft, "
            "prospect grade 88.7. A first-round receiver walking into a "
            "room with two entrenched alphas: the talent is real, the "
            "path to targets is not."
        ),
        "subjects": [
            _sub("Makai Lemon", "WR", "PHI", "primary", -1, "Stock Down",
                 "Alpha-blocked as a rookie: A.J. Brown and DeVonta Smith "
                 "own the targets, so his path runs through an injury.",
                 ["Path to targets: entrenched prime alpha in front of him."]),
            _sub("A.J. Brown", "WR", "PHI", "arrival", 0, "Balanced",
                 "A real second and third receiver gives the alpha more "
                 "room to work; his share is not threatened by a rookie.",
                 ["Stage 1 Role: PHI WR1, unchanged."]),
            _sub("DeVonta Smith", "WR", "PHI", "arrival", 0, "Balanced",
                 "Same read as Brown: the room got deeper, his role did not "
                 "get smaller.",
                 ["Stage 1 Role: PHI WR2, unchanged."]),
        ],
    },
    {
        "id": "preview-mock-walker",
        "sort_date": "2026-03-11",
        "date_label": "Mar 11",
        "type": "Signing",
        "headline": "Kenneth Walker III signs with Kansas City",
        "detail": (
            "Seattle Seahawks to Kansas City Chiefs. 3 years, $33M, $11M "
            "per year. A top back gets paid by a contender and walks into "
            "the clear lead job on one of the league's best offenses."
        ),
        "subjects": [
            _sub("Kenneth Walker III", "RB", "KC", "primary", 1, "Stock Up",
                 "Paid like a lead back by a contender and projected as the "
                 "clear RB1: role, money and offense all point the same way.",
                 ["Stage 1 Role: SEA RB1 to projected KC RB1, no committee in front.",
                  "Contract: 3 years, $33M reported, a real commitment at RB."]),
            _sub("Zach Charbonnet", "RB", "SEA", "departure", 1, "Stock Up",
                 "The departure vacates the Seattle backfield; he inherits "
                 "the lead role in the room left behind.",
                 ["Stage 1 Role: SEA RB2 to projected RB1 among the remaining room."]),
            _sub("Isiah Pacheco", "RB", "KC", "arrival", -1, "Stock Down",
                 "A paid lead back arriving is a direct demotion for the "
                 "incumbent.",
                 ["Stage 1 Role: KC RB1 to projected RB2 behind the signing."]),
            _sub("Brashard Smith", "RB", "KC", "arrival", 0, "Balanced",
                 "His receiving-back niche survives the signing; the early "
                 "down work was never his.",
                 ["Stage 1 Role: pass-game back, role unchanged."]),
        ],
    },
    {
        "id": "preview-mock-allgeier",
        "sort_date": "2026-03-12",
        "date_label": "Mar 12",
        "type": "Signing",
        "headline": "Tyler Allgeier signs with Arizona",
        "detail": (
            "Atlanta Falcons to Arizona Cardinals. Free agent signing, "
            "joins James Conner in the Arizona backfield as the power "
            "complement."
        ),
        "subjects": [
            _sub("Tyler Allgeier", "RB", "ARI", "primary", 0, "Balanced",
                 "Same job, new team: a committee power role in Arizona "
                 "mirrors the one he left in Atlanta.",
                 ["Stage 1 Role: committee RB2 in both rooms."]),
            _sub("James Conner", "RB", "ARI", "arrival", -1, "Stock Down",
                 "A proven early-down back arriving trims his carry share "
                 "at the margins.",
                 ["Stage 1 Role: RB1 with a stronger RB2 behind him."]),
        ],
    },
    {
        "id": "preview-mock-flowers",
        "sort_date": "2026-03-10",
        "date_label": "Mar 10",
        "type": "Extension",
        "headline": "Zay Flowers signs a big extension with Baltimore",
        "detail": (
            "Baltimore Ravens. 4 years, $96M. A big extension for an "
            "incumbent alpha boosts and insulates him: the team just told "
            "you the target tree runs through him."
        ),
        "subjects": [
            _sub("Zay Flowers", "WR", "BAL", "primary", 1, "Stock Up",
                 "The extension entrenches the alpha and insulates the "
                 "role for years.",
                 ["Contract: 4 years, $96M reported; pay rank is context, "
                  "the commitment is the signal."]),
            _sub("Lamar Jackson", "QB", "BAL", "arrival", 0, "Balanced",
                 "His top target staying put is stability, not a change.",
                 ["Stage 1 Role: QB1, unchanged."]),
            _sub("Mark Andrews", "TE", "BAL", "arrival", 0, "Balanced",
                 "The extension does not move his share either way.",
                 ["Stage 1 Role: TE1, unchanged."]),
        ],
    },
    {
        "id": "preview-mock-kelce",
        "sort_date": "2026-03-08",
        "date_label": "Mar 8",
        "type": "Status",
        "headline": "Travis Kelce retirement decision pending",
        "detail": (
            "Kansas City Chiefs. Unresolved news stays a lean: while he "
            "decides, the room behind him cannot be priced as his."
        ),
        "subjects": [
            _sub("Travis Kelce", "TE", "KC", "primary", -1, "Stock Down",
                 "A lean down while he decides; flips if he returns.",
                 ["Unresolved news is a lean, never a settled call."]),
            _sub("Patrick Mahomes", "QB", "KC", "arrival", 0, "Balanced",
                 "Nothing about his outlook settles until Kelce does.",
                 ["Stage 1 Role: QB1, unchanged."]),
        ],
    },
    {
        "id": "preview-mock-pickens",
        "sort_date": "2026-03-05",
        "date_label": "Mar 5",
        "type": "Status",
        "headline": "George Pickens franchise tagged by Dallas",
        "detail": (
            "Dallas Cowboys. Franchise tag, about $22M for one year. A "
            "tag is not a commitment: the team declined to sign him "
            "long-term, so there is no insulation past this season."
        ),
        "subjects": [
            _sub("George Pickens", "WR", "DAL", "primary", 0, "Balanced",
                 "Role holds for one year; the tag commits the team to "
                 "nothing past it.",
                 ["Contract: franchise tag, one year; no long-term insulation."]),
            _sub("Dak Prescott", "QB", "DAL", "arrival", 0, "Balanced",
                 "His alpha is back for a year; nothing longer is settled.",
                 ["Stage 1 Role: QB1, unchanged."]),
        ],
    },
    {
        "id": "preview-mock-carolina-coach",
        "sort_date": "2026-02-18",
        "date_label": "Feb 18",
        "type": "Coaching",
        "headline": "Carolina hires a pass-first head coach",
        "detail": (
            "Carolina Panthers. Coaching calls come only from what "
            "travels: the new coach's pace, pass rate and positional "
            "target shares, delta'd against the outgoing staff."
        ),
        "subjects": [
            _sub("Bryce Young", "QB", "CAR", "primary", 1, "Stock Up",
                 "A pass-first hire built around him raises his volume "
                 "ceiling.",
                 ["Coaching tendency: pass-first profile vs the outgoing staff."]),
            _sub("Tetairoa McMillan", "WR", "CAR", "arrival", 1, "Stock Up",
                 "The passing tree points up with the hire, and he sits "
                 "at the top of it.",
                 ["Coaching tendency: positional target share rises for the WR1."]),
            _sub("Chuba Hubbard", "RB", "CAR", "arrival", 0, "Balanced",
                 "Pass-first cuts carry volume but adds receiving work; "
                 "the two offset.",
                 ["Coaching tendency: carry share down, checkdown work up."]),
        ],
    },
    {
        "id": "preview-mock-depth",
        "sort_date": "2026-03-10",
        "date_label": "Mar 10",
        "type": "Signing",
        "headline": "Depth Receiver signs with the New York Jets",
        "detail": (
            "A depth receiver signs a minor deal. Immaterial move: no "
            "projected role change for him or for the room he joins."
        ),
        "subjects": [
            _sub("Depth Receiver", "WR", "NYJ", "primary", None, "No Call",
                 "A move the data cannot honestly grade is posted as a No "
                 "Call, never a guess.",
                 ["No projected depth-chart movement for any subject."]),
        ],
    },
]


def dummy_events():
    """A fresh copy of the preview-only mock-data events, newest first."""
    return copy.deepcopy(_DUMMY_EVENTS)


def preview_feed(feed):
    """The stored feed with the mock-data events prepended, for preview only.

    ``feed`` may be None (no stored calls built yet); the preview still
    needs testable content, so it synthesises the minimal feed shell.
    The stored feed object is never mutated.
    """
    out = copy.deepcopy(feed) if isinstance(feed, dict) else {
        "asof_season": 2026,
        "data_through_season": 2025,
        "generated_at": "",
        "events": [],
    }
    out["events"] = dummy_events() + list(out.get("events") or [])
    out["preview"] = True
    out["preview_dummy_events"] = len(_DUMMY_EVENTS)
    return out
