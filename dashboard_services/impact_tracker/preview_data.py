"""Mock-data events for the Impact Tracker admin preview.

These events exist only so the site owner can test the real tracker
page outside NFL offseason mode, populated exactly the way the
approved Impact Tracker mock is populated: the mock's own 13 sample
transactions in its own order, with its verdicts, glance cells, maps,
Why breakdowns, Stock board and Team impact grades, transcribed from
the mock's source. They are served ONLY on the admin preview path
(see app.py). They are never written to data/calls.json, never
served to the public, and never appear once the tracker is live in
offseason mode.

The mock's "Major" verdict variants appear in this preview data
only, so the preview matches the mock one-for-one; the shipped feed
taxonomy stays Stock Up / Stock Down / Balanced / No Call.
Every subject's evidence starts with the preview marker.
"""
from __future__ import annotations

import copy

_MARK = "PREVIEW MOCK DATA: sample scenario from the approved mock, for page testing only."
_TRIGGER = "Preview data only, transcribed from the approved mock for page testing."


def _sub(name, pos, team, role, call, label, reason, evidence, **extra):
    sub = {
        "name": name, "pos": pos, "team": team, "role": role,
        "call": call, "label": label, "reason": reason,
        "trigger": _TRIGGER, "evidence": [_MARK] + evidence,
    }
    sub.update(extra)
    return sub


def _why(head, lead, closing=None, for_=None, against=None, offsetting=None):
    why = {"head": head, "lead": lead}
    if for_:
        why["for"] = for_
    if against:
        why["against"] = against
    if offsetting:
        why["offsetting"] = offsetting
    if closing:
        why["closing"] = closing
    return why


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
            "in the league's worst spot for a back: Arizona's running "
            "back environment index is 19.4, bottom tier, with poor run "
            "blocking and trailing scripts that cut rushing volume. His "
            "role points up. The environment is extreme enough to "
            "originate the call the other way. The talent is not the "
            "question, the landing spot is."
        ),
        "glance": [
            ("Backfield", "Love leads", "neutral"),
            ("RB environment index", "19.4, bottom tier", "bad"),
            ("Run blocking", "Poor", "bad"),
            ("Interior blocking", "Bottom tier", "bad"),
            ("Team scoring", "Low", "bad"),
            ("Trailing scripts", "Cut carries", "bad"),
            ("Checkdown work", "Low", "bad"),
            ("Prospect grade", "91.4", "good"),
            ("Draft capital", "Pick 1.03", "good"),
        ],
        "map": {
            "title": "Run Map · Love carry direction vs Arizona run blocking by gap",
            "toggle": ["Carries", "Yards"],
            "left": {
                "head": "Jeremiyah Love · Notre Dame",
                "sub": "Carries · % of carries by direction · 253 att · 2025",
                "tiles": [
                    {"top": "Left", "big": "28%", "small": "71 att"},
                    {"top": "Middle", "big": "44%", "small": "112 att", "hot": True},
                    {"top": "Right", "big": "28%", "small": "70 att"},
                ],
            },
            "right": {
                "head": "Arizona Cardinals",
                "sub": "Run block grade by gap · 2025",
                "tiles": [
                    {"top": "Left end", "big": "62.0", "small": "Mid tier"},
                    {"top": "Left tackle", "big": "60.4", "small": "Mid tier"},
                    {"top": "Middle", "big": "48.4", "small": "Bottom tier", "bad": True},
                    {"top": "Right tackle", "big": "59.8", "small": "Mid tier"},
                    {"top": "Right end", "big": "61.6", "small": "Mid tier"},
                ],
            },
            "caption": (
                "Middle is the read. He lives between the tackles, Arizona "
                "is bottom tier there, and the overall run block grade is "
                "not good enough to cover it."
            ),
        },
        "subjects": [
            _sub("Jeremiyah Love", "RB", "ARI", "primary", -1, "Stock Down",
                 "That rule is the call: stock down on the landing spot, not the player.",
                 ["Stage 1 Role: lead back, the 1A, with Benson as the complement."],
                 profile="Rising Core · Age 21",
                 why=_why(
                     "Notre Dame → Arizona Cardinals · Lead back, the 1A · Pick 1.03",
                     "That rule is the call: stock down on the landing spot, not the player.",
                     closing=(
                         "Role points up, and it is the primary: at pick 1.03, "
                         "Love projects as the lead back, the 1A, with Benson "
                         "as the complement. Capital backs the role instead of "
                         "fighting it. Role and capital say up. The situation "
                         "legs say down, and they are the ones tied to his "
                         "carries."),
                     for_=[("Role", "Lead back, the 1A"),
                           ("Capital", "Pick 1.03")],
                     against=[("Environment", "Arizona RB environment 19.4, bottom tier"),
                              ("Run blocking", "Poor overall and between the tackles"),
                              ("Team / scripts", "Scripts cut carries, scoring caps TDs"),
                              ("Receiving floor", "Low checkdown, little designed work")])),
            _sub("Trey Benson", "RB", "ARI", "arrival", -2, "Major Stock Down",
                 "The drafted back is his replacement, not his partner.",
                 ["Stage 1 Role: complement behind Jeremiyah Love."],
                 why=_why("Arizona Cardinals · Complement behind Jeremiyah Love",
                          "The drafted back is his replacement, not his partner.")),
            _sub("Tyler Allgeier", "RB", "ARI", "arrival", -2, "Major Stock Down",
                 "Drafting Love at 1.03 ends that split before it starts: he opens as the third back in the room he just joined.",
                 ["Signed in March to split the backfield with Benson."],
                 why=_why("Arizona Cardinals · Third back after the Love pick",
                          "Drafting Love at 1.03 ends that split before it starts: he opens as the third back in the room he just joined.",
                          closing="Signed in March to split the backfield with Benson.")),
            _sub("Kyler Murray", "QB", "ARI", "arrival", 0, "Balanced",
                 "A real run threat helps the offense, play action volume does not change his own outlook.",
                 ["Stage 1 Role: QB1, unchanged by a running back pick."],
                 why=_why("Arizona Cardinals",
                          "A real run threat helps the offense, play action volume does not change his own outlook.")),
        ],
    },
    {
        "id": "preview-mock-allgeier",
        "sort_date": "2026-03-12",
        "date_label": "Mar 12",
        "type": "Signing",
        "headline": "Tyler Allgeier signs with Arizona",
        "banner_chip": "Superseded",
        "banner": (
            "Calls on this card are frozen as made on Mar 12. The room "
            "changed later: Jeremiyah Love drafted by Arizona · Apr 24."
        ),
        "detail": (
            "Atlanta Falcons to Arizona Cardinals. Free agent signing. "
            "Joins Trey Benson in the Arizona backfield as the early-down "
            "half of a split."
        ),
        "subjects": [
            _sub("Tyler Allgeier", "RB", "ARI", "primary", 0, "Balanced",
                 "The situation caps it, poor run blocking and a low scoring offense, so the role gain and the landing spot offset. Balanced.",
                 ["Stage 1 Role: committee RB2 in both rooms."],
                 why=_why(
                     "Atlanta Falcons → Arizona Cardinals · Early down half of a split with Benson",
                     "The situation caps it, poor run blocking and a low scoring offense, so the role gain and the landing spot offset. Balanced.",
                     closing="A real role opens: the early down half of a two back room, with goal line work in play.",
                     for_=[("Role", "Early down half of a split")],
                     against=[("Situation", "Poor run blocking, low scoring")],
                     offsetting=[("Net", "Role gain and landing spot offset")])),
            _sub("Trey Benson", "RB", "ARI", "arrival", -1, "Stock Down",
                 "His profile does not change, the room does.",
                 ["Stage 1 Role: lead back, now sharing with Allgeier."],
                 why=_why("Arizona Cardinals · Lead back, now sharing with Allgeier",
                          "His profile does not change, the room does.",
                          closing="A second early down back takes a real share of the work that was his.")),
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
            "prospect grade 88.7. A good receiver lands behind an "
            "entrenched alpha: DeVonta Smith holds the top role in his "
            "prime, so Lemon's path to targets is blocked and his "
            "opportunity is capped before it starts."
        ),
        "glance": [
            ("Path to targets", "Blocked", "bad"),
            ("Alpha ahead", "Entrenched prime", "bad"),
            ("Opportunity", "Capped", "bad"),
            ("Prospect grade", "88.7", "good"),
        ],
        "subjects": [
            _sub("Makai Lemon", "WR", "PHI", "primary", -1, "Stock Down",
                 "The path opens only if Smith misses time or is moved.",
                 ["Path to targets: entrenched prime alpha in front of him."],
                 profile="Rising Core · Age 21",
                 why=_why(
                     "USC → Philadelphia Eagles · Behind DeVonta Smith, the entrenched alpha · Pick 1.24",
                     "The path opens only if Smith misses time or is moved.",
                     closing=(
                         "Path to targets is the role read: DeVonta Smith is "
                         "an entrenched prime alpha, so the primary role is "
                         "blocked and the opportunity translation is capped. "
                         "That is the whole call: stock down on the blocked "
                         "path alone."),
                     against=[("Path", "Blocked by an entrenched prime alpha"),
                              ("Opportunity", "Capped while Smith is the alpha")],
                     offsetting=[("What opens it", "Smith misses time or is moved")])),
            _sub("DeVonta Smith", "WR", "PHI", "arrival", 0, "Balanced",
                 "Lemon is an heir on a year two timeline, not a threat to the alpha role this season, and a future ripple with no vacated or taken share yet stays balanced.",
                 ["Stage 1 Role: PHI WR1, unchanged."],
                 why=_why("Philadelphia Eagles · The alpha, Lemon is his heir on a year two timeline",
                          "Lemon is an heir on a year two timeline, not a threat to the alpha role this season, and a future ripple with no vacated or taken share yet stays balanced.",
                          closing="No share moves today.")),
            _sub("Jalen Hurts", "QB", "PHI", "arrival", 0, "Balanced",
                 "No change to his role or volume, so no call moves off the default.",
                 ["Stage 1 Role: QB1, unchanged."],
                 why=_why("Philadelphia Eagles",
                          "No change to his role or volume, so no call moves off the default.",
                          closing="Adds a receiver behind his alpha.")),
        ],
    },
    {
        "id": "preview-mock-walker",
        "sort_date": "2026-03-11",
        "date_label": "Mar 11",
        "type": "Signing",
        "headline": "Kenneth Walker III signs with Kansas City",
        "detail": (
            "Seattle Seahawks to Kansas City Chiefs, 3 years, $33M, $11M "
            "per year. Walker to the Chiefs is the cleanest stock up of "
            "the spring: a workhorse back walking into the league's best "
            "offense with the lead job open."
        ),
        "glance": [
            ("Lead role", "Clear", "good"),
            ("Offense", "Top tier", "good"),
            ("Run blocking", "Solid", "good"),
            ("Checkdown work", "Designed", "good"),
        ],
        "subjects": [
            _sub("Kenneth Walker III", "RB", "KC", "primary", 2, "Major Stock Up",
                 "Role, opportunity, and situation all point the same way: stock up.",
                 ["Stage 1 Role: SEA RB1 to projected KC RB1, no committee in front."],
                 profile="Core Piece · Age 26",
                 why=_why(
                     "Seattle Seahawks → Kansas City Chiefs · Lead back · 3 yrs · $33M",
                     "Role, opportunity, and situation all point the same way: stock up.",
                     closing=(
                         "The chain lines up end to end. Primary: the lead "
                         "job is his, a committee seat in Seattle becomes "
                         "the clear lead role in Kansas City. Translation: "
                         "featured back touches, built off his own workload "
                         "in the bigger job. Situation read for a back: a "
                         "top offense, a solid run blocking grade, a "
                         "quarterback who checks down, and an offense that "
                         "designs screens and routes for its backs, so the "
                         "touches come with receiving work attached."),
                     for_=[("Role", "Lead job is his"),
                           ("Opportunity", "Featured back touches"),
                           ("Situation", "Top offense, solid blocking, designed receiving work")])),
            _sub("Zach Charbonnet", "RB", "SEA", "departure", 1, "Stock Up",
                 "Clear path to the Seattle lead job Walker leaves behind.",
                 ["Stage 1 Role: SEA RB2 to projected RB1 among the remaining room."],
                 why=_why("Seattle Seahawks · Clear path to the Seattle lead job",
                          "Clear path to the Seattle lead job Walker leaves behind.")),
            _sub("Isiah Pacheco", "RB", "KC", "arrival", -2, "Major Stock Down",
                 "From starter to change of pace in one signing.",
                 ["Stage 1 Role: KC RB1 to projected RB2 behind the signing."],
                 why=_why("Kansas City Chiefs · From starter to change of pace",
                          "From starter to change of pace in one signing.")),
            _sub("Patrick Mahomes", "QB", "KC", "arrival", 0, "Balanced",
                 "A ripple with no direct share path of its own stays balanced under the higher ripple bar.",
                 ["Stage 1 Role: QB1, unchanged."],
                 why=_why("Kansas City Chiefs",
                          "A ripple with no direct share path of its own stays balanced under the higher ripple bar.",
                          closing="A better checkdown helps the offense, but his own role and volume do not change.")),
        ],
    },
    {
        "id": "preview-mock-hall",
        "sort_date": "2026-03-11",
        "date_label": "Mar 11",
        "type": "Signing",
        "headline": "Breece Hall signs with Denver",
        "detail": (
            "New York Jets to Denver Broncos, 3 years, $39M, $13M per "
            "year. Hall leaves a broken offense for a run first team "
            "with a top five run blocking grade and an offense that "
            "designs receiving work for its backs. The role was already "
            "there, and the situation finally matches it."
        ),
        "glance": [
            ("Lead role", "Clear", "good"),
            ("Run blocking", "Top 5", "good"),
            ("Receiving design", "Built in", "good"),
        ],
        "subjects": [
            _sub("Breece Hall", "RB", "DEN", "primary", 1, "Stock Up",
                 "Role and situation point up together: stock up.",
                 ["Stage 1 Role: lead back from day one."],
                 profile="Core Piece · Age 25",
                 why=_why(
                     "New York Jets → Denver Broncos · Lead back from day one · 3 yrs · $39M",
                     "Role and situation point up together: stock up.",
                     closing=(
                         "Unquestioned lead job from day one, and the role "
                         "holds from the Jets to Denver. Situation read for "
                         "a back: a top five run blocking grade, a better "
                         "offense, and designed checkdown and route work "
                         "for the back, all clear upgrades on the Jets."),
                     for_=[("Role", "Unquestioned lead job"),
                           ("Situation", "Top 5 run blocking, designed back receiving work")])),
            _sub("RJ Harvey", "RB", "DEN", "arrival", -2, "Major Stock Down",
                 "Pushed from lead back to a committee ceiling.",
                 ["Stage 1 Role: lead back to committee ceiling."],
                 why=_why("Denver Broncos · From lead back to a committee ceiling",
                          "Pushed from lead back to a committee ceiling.")),
            _sub("Bo Nix", "QB", "DEN", "arrival", 0, "Balanced",
                 "Better run game, but the checkdown work now runs through Hall.",
                 ["Stage 1 Role: QB1, unchanged."],
                 why=_why("Denver Broncos",
                          "Better run game, but the checkdown work now runs through Hall.")),
        ],
    },
    {
        "id": "preview-mock-brown",
        "sort_date": "2026-03-10",
        "date_label": "Mar 10",
        "type": "Trade",
        "headline": "A.J. Brown traded to New England",
        "detail": (
            "Philadelphia Eagles to New England Patriots, dealt for a "
            "2027 second round pick and a fourth. Brown stays an alpha, "
            "but the quarterback and offense are a step down from "
            "Philadelphia. Role holds, situation falls, and the two "
            "cancel. The big winner of this trade is the receiver he "
            "leaves behind."
        ),
        "glance": [
            ("Brown role", "Clear alpha", "good"),
            ("QB change", "Step down", "bad"),
            ("Offense change", "Step down", "bad"),
            ("Net for Brown", "Cancels out", "neutral"),
            ("Smith new role", "Clear WR1", "good"),
        ],
        "subjects": [
            _sub("A.J. Brown", "WR", "NE", "primary", 0, "Balanced",
                 "A modifier alone cannot create a down call, so the chain nets out balanced.",
                 ["Stage 1 Role: still the clear first read."],
                 profile="Core Piece · Age 29",
                 why=_why(
                     "Philadelphia Eagles → New England Patriots · Still the clear first read",
                     "A modifier alone cannot create a down call, so the chain nets out balanced.",
                     closing=(
                         "Primary holds: still the clear first read, so role "
                         "and opportunity do not move. The situation "
                         "modifier points down on quarterback and passing "
                         "offense."),
                     against=[("Situation", "QB and passing offense step down")],
                     offsetting=[("Role", "Still the clear first read"),
                                 ("Net", "A modifier alone cannot create a down call")])),
            _sub("DeVonta Smith", "WR", "PHI", "departure", 2, "Major Stock Up",
                 "Brown leaving makes him the Eagles' clear WR1, the single biggest ripple of the offseason.",
                 ["Stage 1 Role: PHI WR2 to clear WR1 with Brown gone."],
                 why=_why("Philadelphia Eagles · Clear WR1 with Brown gone",
                          "Brown leaving makes him the Eagles' clear WR1, the single biggest ripple of the offseason.")),
            _sub("Jalen Hurts", "QB", "PHI", "departure", -1, "Stock Down",
                 "Loses his best contested catch receiver, the passing ceiling trims.",
                 ["Stage 1 Role: QB1, loses his alpha."],
                 why=_why("Philadelphia Eagles",
                          "Loses his best contested catch receiver, the passing ceiling trims.")),
            _sub("Drake Maye", "QB", "NE", "arrival", 1, "Stock Up",
                 "Finally has a true alpha to build the passing game around.",
                 ["Stage 1 Role: QB1, true alpha added."],
                 why=_why("New England Patriots · True alpha added in Brown",
                          "Finally has a true alpha to build the passing game around.")),
        ],
    },
    {
        "id": "preview-mock-flowers",
        "sort_date": "2026-03-10",
        "date_label": "Mar 10",
        "type": "Extension",
        "headline": "Zay Flowers signs a big extension with Baltimore",
        "detail": (
            "Baltimore Ravens · 4 years, $96M · $24M per year. No team "
            "change and no role change: Baltimore extended its own alpha "
            "for four years, and he stays exactly where he was, the "
            "first read in the same offense with the same quarterback. "
            "An extension on its own originates no call, so the stock "
            "holds where it started."
        ),
        "glance": [
            ("Role change", "None", "neutral"),
            ("Team change", "None", "neutral"),
            ("Alpha role", "Holds", "neutral"),
            ("Room behind him", "Unchanged", "neutral"),
        ],
        "subjects": [
            _sub("Zay Flowers", "WR", "BAL", "primary", 0, "Balanced",
                 "Balanced, where every call starts.",
                 ["No role moved, so no call starts."],
                 profile="Core Piece · Age 25",
                 why=_why(
                     "Baltimore Ravens · Alpha, role unchanged · 4 yrs · $96M",
                     "Balanced, where every call starts.",
                     closing=(
                         "The extension is the event, and it changes nothing "
                         "the chain reads: same team, same role, same "
                         "quarterback, same share. Role is the only "
                         "originator, and no role moved, so no call starts. "
                         "The extension is a fact about his deal, not a "
                         "reason for a call."),
                     offsetting=[("Role", "No change, still the alpha"),
                                 ("Opportunity", "Same share in the same offense"),
                                 ("Net", "No leg originates a call, balanced")])),
            _sub("Rashod Bateman", "WR", "BAL", "arrival", 0, "Balanced",
                 "The path up is blocked on role alone: the alpha job is held by an entrenched prime receiver, so his path to a bigger role stays blocked, which is a ceiling note, not a stock move.",
                 ["Stage 1 Role: snap role unchanged."],
                 why=_why("Baltimore Ravens · Snap role unchanged, path blocked by the alpha",
                          "The path up is blocked on role alone: the alpha job is held by an entrenched prime receiver, so his path to a bigger role stays blocked, which is a ceiling note, not a stock move.",
                          closing="His snap role does not change today, so there is no primary move.")),
            _sub("Lamar Jackson", "QB", "BAL", "arrival", 0, "Balanced",
                 "A ripple with no direct share path stays balanced.",
                 ["Stage 1 Role: QB1, unchanged."],
                 why=_why("Baltimore Ravens",
                          "A ripple with no direct share path stays balanced.",
                          closing="His top target staying put is stability, not a change in his own role or volume.")),
        ],
    },
    {
        "id": "preview-mock-etienne",
        "sort_date": "2026-03-09",
        "date_label": "Mar 9",
        "type": "Trade",
        "headline": "Travis Etienne Jr. traded to Chicago",
        "detail": (
            "Jacksonville Jaguars to Chicago Bears, dealt for a 2027 "
            "second round pick. Etienne takes over a backfield that fed "
            "its lead back all season, behind a rebuilt line. His old "
            "room is the other half of this story, and so is the starter "
            "he displaces."
        ),
        "glance": [
            ("Etienne role", "Lead back", "good"),
            ("Trade price", "2027 2nd", "good"),
            ("Tuten new role", "Lead back", "good"),
            ("Swift new role", "Committee", "bad"),
        ],
        "subjects": [
            _sub("Travis Etienne Jr.", "RB", "CHI", "primary", 1, "Stock Up",
                 "Chicago spent a second round pick to get him, that is a plan, not a flier.",
                 ["Stage 1 Role: lead back in Chicago."],
                 profile="Win-Now Vet · Age 27",
                 why=_why("Jacksonville Jaguars → Chicago Bears · Lead back · Dealt for a 2027 2nd",
                          "Chicago spent a second round pick to get him, that is a plan, not a flier.",
                          closing="Lead job in a high touch backfield.")),
            _sub("Bhayshul Tuten", "RB", "JAX", "departure", 2, "Major Stock Up",
                 "Inherits the Jacksonville lead role at 22, the clearest ripple up on the board.",
                 ["Stage 1 Role: inherits the lead role."],
                 why=_why("Jacksonville Jaguars · Inherits the lead role",
                          "Inherits the Jacksonville lead role at 22, the clearest ripple up on the board.")),
            _sub("D'Andre Swift", "RB", "CHI", "arrival", -2, "Major Stock Down",
                 "Receiving work is the one leg keeping any value at all.",
                 ["Stage 1 Role: starting job to committee seat."],
                 profile="Fading Star · Age 27",
                 why=_why("Chicago Bears · From starting job to committee seat",
                          "Receiving work is the one leg keeping any value at all.",
                          closing="The clearest loser of the spring: a starting job became a committee seat in this one transaction.")),
            _sub("Kyle Monangai", "RB", "CHI", "arrival", 0, "Balanced",
                 "Short yardage role survives the trade untouched.",
                 ["Stage 1 Role: short yardage role survives."],
                 why=_why("Chicago Bears · Short yardage role survives",
                          "Short yardage role survives the trade untouched.")),
        ],
    },
    {
        "id": "preview-mock-kelce",
        "sort_date": "2026-03-08",
        "date_label": "Mar 8",
        "type": "Status",
        "type_label": "Retirement watch",
        "headline": "Travis Kelce retirement decision pending",
        "detail": (
            "Kansas City Chiefs to Undecided, decision expected before "
            "the draft. His stock points down while he decides, and it "
            "is a lean, not a verdict: one more season is still a "
            "Win-Now Vet season. An announced return flips the call the "
            "same day."
        ),
        "glance": [
            ("Decision", "Pending", "bad"),
            ("Age", "37", "neutral"),
            ("If he returns", "Call flips up", "good"),
            ("Hedge on roster", "Noah Gray", "neutral"),
        ],
        "subjects": [
            _sub("Travis Kelce", "TE", "KC", "primary", -1, "Stock Down",
                 "A signed return makes this stock up for contenders overnight.",
                 ["Unresolved news is a lean, never a settled call."],
                 profile="Cliff Edge · Age 37",
                 why=_why("Kansas City Chiefs · Decision pending",
                          "A signed return makes this stock up for contenders overnight.",
                          closing=(
                              "Every week without an answer, buyers price in "
                              "the walk away, and while the decision is open "
                              "there is no season to project at all."))),
            _sub("Noah Gray", "TE", "KC", "arrival", 0, "Balanced",
                 "A conditional ripple with no cleared path yet stays balanced, and flips the day a retirement is actually announced.",
                 ["Stage 1 Role: next man up only if Kelce walks."],
                 why=_why("Kansas City Chiefs · Next man up if Kelce walks",
                          "A conditional ripple with no cleared path yet stays balanced, and flips the day a retirement is actually announced.",
                          closing="Next man up only if Kelce walks.")),
        ],
    },
    {
        "id": "preview-mock-pierce",
        "sort_date": "2026-03-07",
        "date_label": "Mar 7",
        "type": "Signing",
        "headline": "Alec Pierce signs with Las Vegas",
        "detail": (
            "Indianapolis Colts to Las Vegas Raiders, 3 years, $51M. "
            "Pierce goes from the third option in Indianapolis to the "
            "top outside receiver on a team with targets open. Role "
            "beats the quarterback downgrade here."
        ),
        "glance": [
            ("Role change", "3rd to top outside", "good"),
            ("QB change", "Downgrade", "bad"),
            ("Net", "Role wins", "good"),
        ],
        "subjects": [
            _sub("Alec Pierce", "WR", "LV", "primary", 1, "Stock Up",
                 "The quarterback downgrade keeps the call from going further.",
                 ["Stage 1 Role: third option to top outside receiver."],
                 profile="Rising Core · Age 26",
                 why=_why("Indianapolis Colts → Las Vegas Raiders · Third option to top outside receiver · 3 yrs · $51M",
                          "The quarterback downgrade keeps the call from going further.",
                          closing=(
                              "Third option to top outside receiver, and the "
                              "opportunity translation follows the role up: a "
                              "bigger job projected off his own share."))),
            _sub("Michael Pittman Jr.", "WR", "IND", "departure", 0, "Balanced",
                 "His role and target share do not change, so the call stays balanced until a real share shift shows.",
                 ["Stage 1 Role: role and target share unchanged."],
                 why=_why("Indianapolis Colts · Role and target share unchanged",
                          "His role and target share do not change, so the call stays balanced until a real share shift shows.",
                          closing="One fewer mouth is a second order ripple, not a vacated share path.")),
            _sub("Tre Tucker", "WR", "LV", "arrival", -1, "Stock Down",
                 "The deep role now belongs to Pierce.",
                 ["Stage 1 Role: deep role now belongs to Pierce."],
                 why=_why("Las Vegas Raiders · Deep role now belongs to Pierce",
                          "The deep role now belongs to Pierce.")),
        ],
    },
    {
        "id": "preview-mock-wandale",
        "sort_date": "2026-03-06",
        "date_label": "Mar 6",
        "type": "Signing",
        "headline": "Wan'Dale Robinson signs with Tennessee",
        "detail": (
            "New York Giants to Tennessee Titans, 4 years, $56M. The "
            "textbook balanced call. The targets are real, Tennessee had "
            "the most open slot snaps in the league, and the offense he "
            "is catching them in is a clear step down. Neither leg wins."
        ),
        "glance": [
            ("Slot opportunity", "League most open", "good"),
            ("Role fit", "Best of career", "good"),
            ("Offense change", "Step down", "bad"),
            ("QB change", "Step down", "bad"),
            ("Net", "Offsetting", "neutral"),
        ],
        "subjects": [
            _sub("Wan'Dale Robinson", "WR", "TEN", "primary", 0, "Balanced",
                 "Offsetting legs land on the default: balanced.",
                 ["Stage 1 Role: featured slot, most open slot snaps in the league."],
                 profile="Rising Core · Age 25",
                 why=_why(
                     "New York Giants → Tennessee Titans · Featured slot, most open slot snaps in the league · 4 yrs · $56M",
                     "Offsetting legs land on the default: balanced.",
                     closing=(
                         "Primary and translation point up: vacated slot "
                         "targets and the best role fit of his career. The "
                         "situation modifier points down just as hard on "
                         "offense and quarterback."),
                     for_=[("Role", "Vacated slot targets, best fit of his career")],
                     against=[("Situation", "Offense and QB step down just as hard")],
                     offsetting=[("Net", "Offsetting legs land on balanced")])),
            _sub("Malik Nabers", "WR", "NYG", "departure", 0, "Balanced",
                 "Coverage tilts further his way, but the Giants' total passing volume falls.",
                 ["Stage 1 Role: top target, unchanged."],
                 why=_why("New York Giants · Top target, coverage tilts further his way",
                          "Coverage tilts further his way, but the Giants' total passing volume falls.")),
        ],
    },
    {
        "id": "preview-mock-pickens",
        "sort_date": "2026-03-05",
        "date_label": "Mar 5",
        "type": "Status",
        "type_label": "Franchise tag",
        "headline": "George Pickens franchise tagged by Dallas",
        "detail": (
            "Dallas Cowboys · 1 year tag, about $22M · No long term "
            "deal. Same player, same team, same role. Pickens stays the "
            "second read in Dallas on a one year tag, and a tag year "
            "changes no depth chart spot, so no call originates and the "
            "stock holds where it started."
        ),
        "glance": [
            ("Role this season", "2nd read, holds", "good"),
            ("Role change", "None", "neutral"),
            ("Opportunity", "Targets hold", "neutral"),
        ],
        "subjects": [
            _sub("George Pickens", "WR", "DAL", "primary", 0, "Balanced",
                 "Balanced, where every call starts.",
                 ["A tag year changes no role, and role is the only originator."],
                 profile="Core Piece · Age 25",
                 why=_why(
                     "Dallas Cowboys · Second read, targets hold this season · Franchise tag · About $22M, 1 year only",
                     "Balanced, where every call starts.",
                     closing=(
                         "Role holds: he is still the second read with real "
                         "targets this season, so the primary does not move. "
                         "A tag year changes no role, and role is the only "
                         "originator, so no call starts."),
                     offsetting=[("Role", "Still the second read, targets hold this season"),
                                 ("Opportunity", "Same share in the same offense"),
                                 ("Net", "No call originates, balanced")])),
            _sub("CeeDee Lamb", "WR", "DAL", "arrival", 0, "Balanced",
                 "Nothing about the alpha role changes: Lamb is still the clear first read, and Pickens holding the second spot leaves his target path exactly where it was.",
                 ["Stage 1 Role: the alpha, unchanged."],
                 why=_why("Dallas Cowboys · The alpha, unchanged",
                          "Nothing about the alpha role changes: Lamb is still the clear first read, and Pickens holding the second spot leaves his target path exactly where it was.")),
        ],
    },
    {
        "id": "preview-mock-carolina-coach",
        "sort_date": "2026-02-18",
        "date_label": "Feb 18",
        "type": "Coaching",
        "headline": "Carolina hires a pass first head coach",
        "detail": (
            "Carolina Panthers · New offensive head coach, top five "
            "passing rate at his last stop. Young is the headline of "
            "the hire, and the tree moves with him. A pass first coach "
            "re-rates every Panther, the quarterback first."
        ),
        "glance": [
            ("Coach pass rate", "Top 5 at last stop", "good"),
            ("Pace", "Up", "good"),
            ("Tendencies that travel", "Pace + pass rate", "good"),
            ("Excluded", "Red zone, stayed behind", "neutral"),
        ],
        "subjects": [
            _sub("Bryce Young", "QB", "CAR", "primary", 1, "Stock Up",
                 "A portable scheme lift built around him earns stock up, and no coaching call goes major on scheme alone.",
                 ["Coaching tendency: pace and pass rate travel with this coach."],
                 profile="Rising Core · Age 25",
                 why=_why("Carolina Panthers",
                          "A portable scheme lift built around him earns stock up, and no coaching call goes major on scheme alone.",
                          closing=(
                              "Only the tendencies that followed this coach "
                              "across both of his stops count: pace and pass "
                              "rate. The red zone tendency stayed with his "
                              "old roster, so it is excluded."))),
            _sub("Tetairoa McMillan", "WR", "CAR", "arrival", 1, "Stock Up",
                 "Alpha role in a higher volume offense.",
                 ["Coaching tendency: positional target share rises for the WR1."],
                 why=_why("Carolina Panthers · Alpha role",
                          "Alpha role in a higher volume offense.")),
            _sub("Chuba Hubbard", "RB", "CAR", "arrival", 0, "Balanced",
                 "Play action volume lifts the offense, passing rate takes carries the other way.",
                 ["Coaching tendency: carry share down, checkdown work up."],
                 why=_why("Carolina Panthers",
                          "Play action volume lifts the offense, passing rate takes carries the other way.")),
        ],
    },
]


# The mock's Stock board, strongest first: (name, pos, team, move,
# label, strength value -2..2, read).
_MOCK_BOARD = [
    ("DeVonta Smith", "WR", "Philadelphia Eagles", "A.J. Brown traded away",
     "Major Stock Up", 2, "Clear WR1 on a top offense, the biggest ripple of the spring"),
    ("Kenneth Walker III", "RB", "Kansas City Chiefs", "Signed, ex Seahawks",
     "Major Stock Up", 2, "Workhorse back walking into the league's best offense with the lead job open"),
    ("Bhayshul Tuten", "RB", "Jacksonville Jaguars", "Role opened by the Etienne trade",
     "Major Stock Up", 2, "Lead role at 22 with nobody signed over him"),
    ("Breece Hall", "RB", "Denver Broncos", "Signed, ex Jets",
     "Stock Up", 1, "Same lead role, far better offense, run blocking grade, and designed back receiving work"),
    ("Zay Flowers", "WR", "Baltimore Ravens", "Extension, 4 years, $96M",
     "Balanced", 0, "Extension with no team change and no role change: nothing originates, the alpha holds where he was"),
    ("Bryce Young", "QB", "Carolina Panthers", "New head coach",
     "Stock Up", 1, "A pass first hire built around him"),
    ("A.J. Brown", "WR", "New England Patriots", "Traded, ex Eagles",
     "Balanced", 0, "Alpha role holds, quarterback downgrade cancels it"),
    ("George Pickens", "WR", "Dallas Cowboys", "Franchise tagged, no long term deal",
     "Balanced", 0, "Tag year, role unchanged: still the second read in Dallas, and no call originates"),
    ("Wan'Dale Robinson", "WR", "Tennessee Titans", "Signed, ex Giants",
     "Balanced", 0, "Best role fit of his career, worst offense of his career"),
    ("Makai Lemon", "WR", "Philadelphia Eagles", "Drafted 1.24",
     "Stock Down", -1, "Blocked by an entrenched prime alpha, opportunity capped while Smith holds the top role"),
    ("Jeremiyah Love", "RB", "Arizona Cardinals", "Drafted 1.03",
     "Stock Down", -1, "Lead back role points up, but Arizona's RB environment index is 19.4, bottom tier, with the stack aligned adverse: the extreme environment rule originates the down"),
    ("Travis Kelce", "TE", "Kansas City Chiefs", "Retirement undecided",
     "Stock Down", -1, "A lean down while he decides, flips if he returns"),
    ("D'Andre Swift", "RB", "Chicago Bears", "Role lost in the Etienne trade",
     "Major Stock Down", -2, "Starter to committee seat in one transaction"),
    ("RJ Harvey", "RB", "Denver Broncos", "Hall signing",
     "Major Stock Down", -2, "Lead back to committee ceiling"),
]

# The mock's Team impact grades: (team, lean, grade, room-bar cells
# filled of 5, note).
_MOCK_TEAMS = [
    ("Philadelphia Eagles", "Stock Up", "A-", 5,
     "Brown leaving points Smith's stock sharply up, and the Lemon pick is blocked behind him, which is why the rookie points down while the alpha holds. Hurts trims the other way, but the room's best asset is the winner."),
    ("Kansas City Chiefs", "Stock Up", "B+", 4,
     "Walker is a clean stock up add: a workhorse back walking into the league's best offense with the lead job open. The pending Kelce decision is the drag on the room."),
    ("Carolina Panthers", "Stock Up", "A", 5,
     "The coaching hire points the whole passing tree up. Young is the headline, McMillan the biggest ripple."),
    ("Baltimore Ravens", "Stock Up", "B+", 4,
     "No role in the room moved: the Flowers extension keeps the alpha and the receivers behind him in the same spots, and Jackson's top target staying put keeps the passing room pointed up."),
    ("Arizona Cardinals", "Stock Down", "C", 2,
     "Spending pick 1.03 on a back and landing him behind poor run blocking including between the tackles, on a low-scoring team whose trailing scripts cut carries, points the room down, Benson most of all."),
    ("Dallas Cowboys", "Balanced", "B-", 3,
     "The Pickens tag changes no role in the room: Lamb stays the clear first read and Pickens holds the second spot, so the room holds balanced."),
    ("Denver Broncos", "Balanced", "B-", 3,
     "Hall points up, Harvey points down just as hard. The room nets out balanced for dynasty."),
    ("Chicago Bears", "Stock Down", "C+", 3,
     "Etienne helps the real offense, but Swift's lost role makes Chicago a stock down room for dynasty."),
]


def dummy_events():
    """A fresh copy of the preview-only mock-data events, in the
    mock's own feed order."""
    return copy.deepcopy(_DUMMY_EVENTS)


def preview_feed(feed):
    """The mock's own dataset, for the admin preview only.

    The preview renders the approved mock one-for-one through the real
    page: its 13 transactions, its Stock board and its Team impact
    grades, and nothing else. The stored feed is never mutated, never
    written back, and still renders on its own in offseason mode.
    """
    out = copy.deepcopy(feed) if isinstance(feed, dict) else {
        "asof_season": 2026,
        "data_through_season": 2025,
        "generated_at": "",
        "events": [],
    }
    out["events"] = dummy_events()
    out["preview"] = True
    out["preview_dummy_events"] = len(_DUMMY_EVENTS)
    out["preview_board"] = copy.deepcopy(_MOCK_BOARD)
    out["preview_teams"] = copy.deepcopy(_MOCK_TEAMS)
    return out
