"""Film Room rubric content: the single source of truth for trait popovers.

Extracted verbatim (descriptions, anchors) and near-verbatim (mark
definitions, condensed only where a table cell ran long) from the Film
Scoring Rubric document (film-scoring-rubric.docx, 2026-12-06). Keyed
by charted position -> trait -> {description, marks, anchors}, in the
same trait order as dashboard_services.film_room.TRAITS. The charting
page renders its trait-header popovers from this structure; do not
copy this content anywhere else.

METHOD_LINES and CHARTING_CALLS below are the shared method and the
charting-calls guidance layer (Kaedon, 2026-12-07). The Rubric sheet
view renders them from here; the rubric document is generated from
here. Same rule: never copy these strings anywhere else.
"""
from __future__ import annotations

RUBRIC: dict = {
  "QB": {
    "Processing and reads": {
      "description": "How fast and how correctly the quarterback works through the coverage after the snap: finding the right receiver in the right order, on time, without staring down the first read.",
      "anchors": "Joe Burrow defines the top end for anticipation and full-field progression speed. Jared Goff is the solid-starter anchor: on time, accurate within structure, less creation when the first picture changes.",
      "marks": {
        "+2": "Full-field read made quickly: eyes move through two or more reads, the throw goes to the correct receiver against the coverage shown, and the ball is out on schedule.",
        "+1": "Correct read with a small cost: right receiver and right decision, but a beat late, or the eyes get there after a hitch.",
        "0": "Routine play: the first read is open by design, a screen, or a one-read concept where processing was not really tested.",
        "-1": "Slow or narrow read: locks onto the first receiver, misses an open later read, or holds the ball and forces the line to protect longer than the concept allows.",
        "-2": "Read is wrong against the coverage: throws into a defender sitting on the route, never sees a dropping defender, or panics out of a clean progression for no pressure reason."
      }
    },
    "Pocket movement and pressure response": {
      "description": "How the quarterback moves inside the pocket and answers pressure: climbing, sliding, and resetting instead of drifting, bailing early, or running into sacks.",
      "anchors": "Patrick Mahomes and Josh Allen define the top end, Mahomes for movement inside a collapsing pocket and Allen for power and calm under contact. A solid-starter picture is a quarterback who reliably steps up and gets the ball out hot rather than creating off-platform throws.",
      "marks": {
        "+2": "Subtle, efficient movement that saves the play: steps up or slides away from the rusher, eyes stay downfield, feet reset, and the throw is delivered from a stable base.",
        "+1": "Handles pressure correctly: escapes the immediate threat or gets the ball out hot, with only minor loss of balance or accuracy.",
        "0": "Clean pocket with no movement required, or pressure arrives so fast that no quarterback could reasonably answer it.",
        "-1": "Movement creates its own problem: drifts backward, drops his eyes, leaves a workable pocket early, or turns a pressure into a sack he could have avoided.",
        "-2": "Breaks down under pressure: turns his back to the coverage, runs into the rusher, takes a sack holding the ball in scoring range, or throws blindly while falling away."
      }
    },
    "Accuracy and placement": {
      "description": "Whether the ball arrives where only the receiver can catch it, in stride and away from leverage, judged separately for clean-pocket throws and for pressure throws. Chart pressure accuracy only on pressure snaps.",
      "anchors": "Joe Burrow defines the top end for placement away from leverage. Justin Herbert is the second top anchor for velocity with location. Jared Goff is the solid-starter anchor for clean-pocket accuracy inside structure.",
      "marks": {
        "+2": "Placement creates the catch: ball leads the receiver into space, sits on the correct shoulder away from the defender, and allows yards after the catch without an adjustment.",
        "+1": "Accurate throw: catchable ball on target with a minor adjustment, or a completion that costs the receiver a step.",
        "0": "Throw is not gradable for placement: throwaway, spike, batted ball, or a clear drop of an on-target pass.",
        "-1": "Off target: receiver must reach, stop, jump, or dive for a ball that should have been routine, or the ball is placed into the defender's leverage.",
        "-2": "Uncatchable or dangerous placement: ball sails, skips, or lands where only the defender can play it, turning a workable throw into an incompletion or an interception chance."
      }
    },
    "Decision-making": {
      "description": "Whether the choice itself was right for the down, distance, score, and coverage: taking the profit that is there, protecting the ball, and knowing when a play is dead.",
      "anchors": "Joe Burrow defines the top end for situational judgment. Jalen Hurts is the second top anchor for ball protection paired with selective aggression. Brock Purdy is the solid-starter anchor: decisive and on schedule within the offense.",
      "marks": {
        "+2": "Best available choice: turns down a tempting risky throw for the correct checkdown, throws it away to save field position, or attacks a genuine one-on-one when the situation calls for it.",
        "+1": "Sound choice with a minor imperfection: the right family of decision, taken a beat late or with a slightly worse option than the best one on the field.",
        "0": "Scripted choice: screen, called run-pass option read that is made for him, or a kneel and spike situation.",
        "-1": "Poor choice: forces a covered throw while a shorter option is open, eats a sack instead of throwing it away, or checks down well short on a down that required pushing the ball.",
        "-2": "Choice risks the game: throws across his body into traffic, attempts a hero ball in field-goal range, or fails to protect the ball with the lead late. The mark stands even if the play happens to succeed."
      }
    },
    "Arm talent": {
      "description": "Raw throwing power and its usable forms: velocity to the far sideline, deep-ball distance with touch, and the ability to drive the ball from a compromised base without it dying.",
      "anchors": "Josh Allen and Justin Herbert define the top end for usable velocity and range. The solid-starter picture is a quarterback who can make every throw inside the numbers on time, even if the far-hash and off-platform throws are selective.",
      "marks": {
        "+2": "NFL-plus velocity or range: drives an out or deep comeback from the far hash with no windup, or launches a deep ball 50-plus air yards that arrives with touch and in stride.",
        "+1": "Above-average arm shown on the play: fits a throw into a tight intermediate window, or a deep ball that travels well but needs a small receiver adjustment.",
        "0": "Routine throw that does not test arm strength: short, inside, or on a platform any college starter can make.",
        "-1": "Arm shows a limit: a deep or far-hash throw hangs, loses velocity off his back foot, or forces the receiver to wait and let the defender recover.",
        "-2": "Arm costs the play: a throw that must be driven arrives soft and is broken up or intercepted, or he avoids a throw the concept called for because he cannot make it."
      }
    },
    "Playmaking and mobility": {
      "description": "What the quarterback creates when the called play fails or by design on the move: escaping, extending, throwing on the run, and gaining yards as a runner without taking needless hits.",
      "anchors": "Josh Allen and Lamar Jackson define the top end, Allen for power creation and Jackson for speed and elusiveness. Jayden Daniels is the solid-starter anchor for designed-run value and scrambling efficiency.",
      "marks": {
        "+2": "Creates points from nothing: escapes a certain sack and finds a receiver downfield, or breaks a designed run for an explosive gain while protecting himself at the end of it.",
        "+1": "Positive creation: extends the play and finds the checkdown, converts with his legs, or throws accurately on a designed rollout or bootleg.",
        "0": "No creation asked for: the play works as called, or he takes a routine sack with no escape route available.",
        "-1": "Creation attempt hurts the play: leaves a working pocket to run into pressure, holds the ball hunting a big play and takes a loss, or takes an avoidable hit as a runner.",
        "-2": "Creation becomes a turnover risk: fumbles while extending, throws late across the field on the run, or reverses field and loses major yardage."
      }
    }
  },
  "RB": {
    "Vision and decisions": {
      "description": "Whether the back reads the blocking as it develops and takes the lane the play offers: pressing the hole, cutting at the right moment, and not abandoning a developing lane too early or too late.",
      "anchors": "Christian McCaffrey defines the top end for patience and lane discipline. Jahmyr Gibbs is the second top anchor for seeing and hitting the cutback. The solid-starter picture is a back who consistently takes the yards the blocking gives him, even without creating extra.",
      "marks": {
        "+2": "Reads it perfectly: presses one lane to move a linebacker, then cuts into the opening he created, or finds the cutback lane the defense over-pursued past.",
        "+1": "Correct decision: takes the designed lane or the clear cutback, with only a small hesitation or one extra step.",
        "0": "No decision to make: the hole is wide open exactly as drawn, or the play is blown up in the backfield before any lane exists.",
        "-1": "Decision costs yards: bounces outside when the inside lane was workable, cuts too early into a filling defender, or dances behind the line and lets the window close.",
        "-2": "Decision kills the play: runs blind into his own blockers, misses a wide-open lane entirely, or reverses field and turns a small gain into a loss."
      }
    },
    "Burst and long speed": {
      "description": "Two gears judged on the same play when both appear: the burst through the hole in the first five yards, and the long speed to finish in the open field.",
      "anchors": "Jahmyr Gibbs and De'Von Achane define the top end for burst paired with finishing speed. Breece Hall is the solid-starter anchor: genuine home-run speed with a bigger frame.",
      "marks": {
        "+2": "Explosive gear shown: reaches full speed through the hole in two steps, or pulls away from defensive backs with an angle on him in the open field.",
        "+1": "Above-average gear: beats a linebacker to the edge, or gains separation in the open field but is eventually caught from behind by a faster defender.",
        "0": "Play never tests speed: short-yardage plunge, goal-line carry, or a run ended at the line by penetration.",
        "-1": "Speed is a step short: gets caught at the second level on a run that should have gone further, or cannot quite reach the corner before the defender closes it.",
        "-2": "Speed costs the explosive play: a clear breakaway lane becomes a modest gain because he is run down immediately, or he is caught from behind by a defensive lineman or linebacker."
      }
    },
    "Contact balance and finish": {
      "description": "Whether the back stays on his feet through contact and ends runs falling forward: absorbing hits, regaining balance, and converting arm tackles into extra yards.",
      "anchors": "Derrick Henry defines the top end for power, balance, and finish. Josh Jacobs is the solid-starter anchor: consistently falls forward and wins the hidden yard at the end of runs.",
      "marks": {
        "+2": "Runs through contact: takes a solid hit from a linebacker or safety, keeps his feet without losing stride, and gains several yards after contact, or drags a tackler to the sticks.",
        "+1": "Finishes well: breaks one arm tackle, falls forward on contact, or keeps balance after a glancing hit to extend the run.",
        "0": "No meaningful contact on the play: untouched run, or tackled cleanly in the open field by a defender with perfect leverage and no chance to stay up.",
        "-1": "Goes down too easily: a single arm tackle or a low ankle grab ends a run that had room to continue, or he is knocked backward on contact.",
        "-2": "Contact ends him in a bad spot: stopped stone cold on short yardage he should convert, driven back for a loss, or loses the ball when hit."
      }
    },
    "Elusiveness": {
      "description": "Making a defender miss in space without losing yardage to do it: jump cuts, spins, hesitation, and open-field moves that create yards rather than just looking good.",
      "anchors": "Bijan Robinson and Jahmyr Gibbs define the top end, Robinson for balance through his cuts and Gibbs for suddenness in tight space. The solid-starter picture is a back who reliably makes the first man miss in the hole, even if open-field moves are limited.",
      "marks": {
        "+2": "Makes a defender miss cleanly in the open field: a defender with a good angle whiffs entirely, and the back keeps his speed and gains extra yards from the move.",
        "+1": "Effective move: slips one tackler in tight space or makes the first man in the hole miss, with a small loss of momentum.",
        "0": "No elusiveness tested: run ends at the line, or he is tackled by multiple defenders arriving together with no single man to beat.",
        "-1": "Move fails or backfires slightly: dances in the hole and lets a second defender arrive, or a juke moves him sideways into another tackler.",
        "-2": "Trying to be elusive kills the play: cuts back into pursuit for a loss, spins into a defender, or gives up a sure short gain hunting a highlight and gets nothing."
      }
    },
    "Receiving": {
      "description": "The full receiving job out of the backfield: releasing cleanly, running a real route when asked, catching naturally away from his body, and turning upfield without a gear-down.",
      "anchors": "Christian McCaffrey defines the top end as a true route runner from the backfield. Jahmyr Gibbs is the second top anchor for speed and hands on designed targets. The solid-starter picture is a back who catches every checkdown cleanly and turns it upfield without fuss.",
      "marks": {
        "+2": "Receiver-level play: wins on a genuine route (angle, option, or wheel), catches away from his frame in stride, or makes a contested or adjusted catch a back is not expected to make.",
        "+1": "Clean receiving play: sure hands on a checkdown or swing pass, immediate turn upfield, or a smooth catch on the move with no double-catch.",
        "0": "No receiving test: stays in to protect, or a screen is blown up by penetration before the catch can be judged.",
        "-1": "Receiving flaw shows: fights the ball, catches against his body and loses the chance for yards after the catch, or rounds a route so the defender closes.",
        "-2": "Receiving costs the offense: drops an open pass, tips a ball into the air, or runs a route so poorly the throw has nowhere to go."
      }
    },
    "Pass protection": {
      "description": "Identifying the blitzer, getting to the right spot, and holding up physically long enough for the throw. Chart only snaps where he is asked to protect and a rusher comes or a read is required.",
      "anchors": "Josh Jacobs and Kyren Williams define the top end for backs who identify, square up, and anchor. The solid-starter picture is a back who is never the reason a protection breaks down, even if he wins by positioning rather than power.",
      "marks": {
        "+2": "Protection wins the snap: scans, picks up the free blitzer or a stunt, squares him up, and anchors so the quarterback can step up and finish the throw.",
        "+1": "Sound protection: blocks the right man and holds up long enough, even if he gives some ground, or executes a clean cut or chip that buys the tackle time.",
        "0": "No protection test: releases immediately into a route by design, or no rusher comes through his area on a play-action fake.",
        "-1": "Protection is late or leaky: identifies the right rusher but arrives late, lunges and whiffs partially, or is walked back into the quarterback's feet.",
        "-2": "Protection fails the play: blocks the wrong man while a free rusher hits the quarterback, whiffs completely, or gives up an immediate sack or forced throwaway."
      }
    }
  },
  "WR": {
    "Release": {
      "description": "Beating press coverage and clean releases off the line: using hands, feet, and leverage to get into the route on time without being rerouted, held up, or pushed to the sideline.",
      "anchors": "Davante Adams and Justin Jefferson define the top end, Adams for hand fighting and footwork at the line and Jefferson for winning any leverage he chooses. The solid-starter picture is a receiver who is never rerouted off his route by ordinary press.",
      "marks": {
        "+2": "Release wins immediately: defeats the jam with hands and feet, stacks the defender or wins inside or outside exactly as the route requires, and is at full speed on schedule.",
        "+1": "Clean release: gets off press or a cushion with minor contact and stays on the route's path and timing.",
        "0": "No release tested: free release against off coverage, motion into the snap, or a run play away from him.",
        "-1": "Release costs time or position: the jam delays the route, he is rerouted wider or thinner than the design, or he gives up the leverage the route needed.",
        "-2": "Release loses the route: he is held up at the line, pushed out of bounds or to the sideline with no room left, or the timing of the whole concept dies waiting for him."
      }
    },
    "Route craft and separation": {
      "description": "The craft inside the route: selling vertical, breaking without drifting or rounding, changing speed, finding the soft spot against zone, and creating real separation at the catch point.",
      "anchors": "Davante Adams and Justin Jefferson define the top end, Adams for releases blending into breaks and Jefferson for separation at every level of the field. Amon-Ra St. Brown is the solid-starter anchor for zone feel and dependable intermediate separation.",
      "marks": {
        "+2": "Separation is created by craft: sells one route and breaks to another, snaps the break without losing speed, or sits perfectly in a zone window, leaving the defender a full step or more behind.",
        "+1": "Good route: crisp break or a well-timed speed change creates a workable window, even if the defender stays in range to contest.",
        "0": "Route is not gradable for craft: go route into a bail defender, screen, rub concept that frees him by design, or the play breaks down before the route develops.",
        "-1": "Route craft leaks: rounds the break so the defender undercuts it, drifts into another defender's zone, telegraphs the break early, or fails to adjust against zone.",
        "-2": "Route craft loses the play: the defender runs the route better than he does, he is blanketed through the break with no window at any point, or a lazy break produces an interception or near-interception."
      }
    },
    "Hands and contested catch": {
      "description": "Catching the ball cleanly and winning when a defender is there: strong hands away from the body, holding through contact, and finishing catches he has to fight for.",
      "anchors": "Mike Evans and A.J. Brown define the top end for contested wins, Evans on downfield jump balls and Brown for strength through contact. Puka Nacua is the solid-starter anchor for toughness over the middle and reliable hands in traffic.",
      "marks": {
        "+2": "Wins a true contested catch: high-points or shields the ball with a defender on him, absorbs contact, and secures it to the ground, or plucks a fast ball away from his body in traffic.",
        "+1": "Strong catch: clean hands catch in stride or through light contact, no double-catch, ball secured immediately.",
        "0": "Catch not gradable: ball uncatchable, clearly thrown away from him, or a target wiped out by a flag or a breakdown elsewhere.",
        "-1": "Hands cost something: double-catch or body catch that kills yards after the catch, or a contested ball arrives and he does not come back to it or fight for position.",
        "-2": "Hands cost the play: drops a catchable ball, lets a defender rip a secured ball out, or a ball goes through his hands into a defender's."
      }
    },
    "Yards after catch": {
      "description": "What happens after a secured catch: immediate transition upfield, breaking the first tackle, and turning a routine catch into extra yards without running himself into trouble.",
      "anchors": "Ja'Marr Chase and CeeDee Lamb define the top end for turning routine catches into explosive plays. The solid-starter picture is a receiver who always transitions north immediately and falls forward, even without breaking tackles.",
      "marks": {
        "+2": "Creates a big play after the catch: breaks or evades the first tackler in space and turns a short or intermediate catch into an explosive gain.",
        "+1": "Good transition: catches and turns upfield in one motion, falls forward through the first contact, or picks the correct side of a block for extra yards.",
        "0": "No yards after catch available: catch on the sideline, in the end zone, on a deep ball caught at full stretch, or tackled instantly by a defender in perfect position.",
        "-1": "Leaves yards on the field: hesitates after the catch, runs sideways or backward without gaining an edge, or goes down on first light contact in space.",
        "-2": "Yards after catch attempt hurts the team: fumbles fighting for extra yards, or dances out of a first down and ends up short of the sticks."
      }
    },
    "Ball tracking and body control": {
      "description": "Finding and adjusting to the ball in the air: tracking deep balls over either shoulder, adjusting to underthrows and back-shoulder throws, and getting feet down in bounds.",
      "anchors": "Justin Jefferson and Ja'Marr Chase define the top end for late adjustments and sideline body control. George Pickens is the solid-starter anchor for downfield tracking and acrobatic adjustments.",
      "marks": {
        "+2": "Elite adjustment: tracks a deep ball without losing speed, adjusts late so the defender cannot, or makes a back-shoulder or sideline catch with full body control and both feet down.",
        "+1": "Good adjustment: finds an underthrown or off-line ball and adjusts cleanly, or makes a sideline catch with a routine toe-tap.",
        "0": "No tracking test: ball arrives on a line on a short route, or the target is uncatchable by any adjustment.",
        "-1": "Tracking is shaky: loses the ball briefly, misjudges depth and must wait or lunge, or drifts so a catchable sideline ball becomes difficult.",
        "-2": "Tracking loses the catch: never finds the ball, turns the wrong way on a deep shot, or steps out of bounds on a catch he had room to make in bounds."
      }
    },
    "Blocking": {
      "description": "Run blocking and screen blocking from the receiver spot: getting to the right defender, engaging with effort and position, and sustaining long enough for the play to pass.",
      "anchors": "Puka Nacua and Amon-Ra St. Brown define the top end for willingness, angles, and sustain from the receiver position. The solid-starter picture is a receiver whose man never makes the tackle on runs to his side.",
      "marks": {
        "+2": "Blocking creates yards: locks onto a safety or corner, sustains through the whistle window, or cracks down so the run breaks to his side for an explosive gain.",
        "+1": "Sound block: takes the correct angle, engages, and holds position long enough for the back to get past, even without moving the defender.",
        "0": "No blocking test: route on a pass play, or a run to the far side where his block cannot affect the play.",
        "-1": "Weak block: arrives late or at a bad angle, gets shed quickly, or gives token effort so his man makes or helps the tackle.",
        "-2": "Blocking fails the play: his man blows up the run or screen, he whiffs entirely in space, or a holding penalty wipes out a gain."
      }
    }
  },
  "TE": {
    "Inline blocking": {
      "description": "Blocking attached to the formation as a true extension of the line: base blocks, down blocks, double teams that climb, and edge setting against defensive ends and outside linebackers.",
      "anchors": "George Kittle defines the top end for power, technique, and effort as an inline blocker. Dallas Goedert is the solid-starter anchor: dependable at the point of attack in both run directions.",
      "marks": {
        "+2": "Blocking wins at the point of attack: drives or seals a defensive end, executes a double team and climbs to the linebacker on time, or sets an edge the run bounces inside of for a gain.",
        "+1": "Sound inline block: holds the point, keeps hands inside and feet moving, and gives the back a workable lane even if he does not displace the defender.",
        "0": "No inline test: detached or in the slot on the play, a pass play with a route, or a run to the far side where his block is irrelevant.",
        "-1": "Leaky inline block: gives ground into the backfield, loses hand position and gets shed, or is late climbing so the linebacker fills unblocked.",
        "-2": "Inline block loses the play: a defensive end crosses his face and makes the tackle, he whiffs on a down block, or a holding penalty negates the run."
      }
    },
    "Route running and separation": {
      "description": "Getting open as a receiver from inline, detached, and slot alignments: releases against linebackers and safeties, breaks that create space, and feel for settling in zone windows.",
      "anchors": "George Kittle and Brock Bowers define the top end, Kittle for seam and play-action separation and Bowers for receiver-level breaks. Mark Andrews is the solid-starter anchor for zone feel and dependable chain-moving routes.",
      "marks": {
        "+2": "Separation like a receiver: wins with a real break against man coverage, sells a block or a flat route and pops open up the seam, or finds and sits in the zone window exactly as the quarterback expects.",
        "+1": "Good route: creates a workable window against a linebacker or safety, with a clean release and a break on time.",
        "0": "Route not gradable: stays in to block, a screen or shovel concept, or the coverage is busted so badly that no route skill was involved.",
        "-1": "Route is covered by craft flaws: rounds breaks a linebacker can drive on, releases so slowly the timing dies, or drifts out of the zone window the play was built on.",
        "-2": "Route produces nothing: blanketed from release to whistle by a single defender, or a misread option or seam route puts him in the same place as another receiver."
      }
    },
    "Hands and contested catch": {
      "description": "Catching in the middle of the field where contact is guaranteed: strong hands in traffic, holding through hits from safeties and linebackers, and winning contested balls with his frame.",
      "anchors": "Brock Bowers and Trey McBride define the top end for natural hands and contested wins at the position. The solid-starter picture is a tight end who catches everything thrown at his frame over the middle and never leaves a ball on the ground.",
      "marks": {
        "+2": "Wins in traffic: secures a ball with a defender draped on him, takes the hit and holds on, or high-points a contested throw using his frame to shield it.",
        "+1": "Reliable catch: clean hands away from his body or a firm catch through light contact, secured immediately with no bobble.",
        "0": "Catch not gradable: uncatchable ball, throwaway in his direction, or a target erased by a breakdown in protection.",
        "-1": "Hands cost something: body-catches and loses yards after the catch, bobbles a routine ball, or does not use his frame and lets a smaller defender play through him.",
        "-2": "Hands cost the play: drops a catchable ball over the middle, loses a secured ball on contact, or tips a pass to a defender."
      }
    },
    "Yards after catch": {
      "description": "Turning catches into extra yards with size and balance: running through arm tackles, using stiff contact to stay up, and showing enough speed or wiggle to threaten after short catches.",
      "anchors": "George Kittle defines the top end for yards after the catch at the position, with Tucker Kraft as the second top anchor for running through contact. Brock Bowers is the solid-starter-plus picture for speed after the catch on designed touches.",
      "marks": {
        "+2": "Creates after the catch: breaks a tackle or runs through a safety and turns a checkdown or short cross into an explosive gain.",
        "+1": "Positive finish: falls forward through first contact, breaks one arm tackle, or turns upfield in stride without a gear-down after the catch.",
        "0": "No yards after catch available: catch in the end zone, on the sideline, or tackled instantly by multiple defenders in position.",
        "-1": "Leaves yards behind: goes down on first light contact in space, or hesitates after the catch and lets pursuit arrive.",
        "-2": "The attempt backfires: fumbles fighting for extra yards, or gives up a first down by running backward and ends up short."
      }
    },
    "Versatility and alignment usage": {
      "description": "How many jobs the tight end can actually do on film: inline, slot, out wide, in the backfield or at fullback, in motion, and as a blocker versus as a receiver, without the defense knowing what is coming. Chart this trait across a game rather than on a single snap where possible; when charting per play, mark it on snaps where a new or demanding alignment is used.",
      "anchors": "Brock Bowers and Trey McBride define the top end for alignment-proof usage across inline, slot, and wide snaps. Sam LaPorta is the solid-starter anchor: credible in every alignment a modern offense uses, even if no single one is elite.",
      "marks": {
        "+2": "Full versatility shown: lines up in three or more alignments in a game and executes each job credibly, blocks inline on one series and wins a route from the slot or outside on another, with no tell for the defense.",
        "+1": "Two-job player: handles a second alignment or role well beyond his base spot, for example motioning into the backfield to lead block, or splitting out and running a real route.",
        "0": "Base usage only: plays his normal alignment doing his normal job, which neither proves nor disproves versatility on that snap.",
        "-1": "Versatility is a tell or a strain: the defense clearly keys run or pass from his alignment, or a second role is attempted and executed below the standard the play needed.",
        "-2": "Versatility fails on film: he cannot hold up inline so the offense stops asking, cannot separate detached, or an alignment experiment produces a blown play."
      }
    }
  }
}

# ── Shared method ───────────────────────────────────────────────────
# Terse lines for the method shared by every position: rendered once
# above the position tabs on the Rubric sheet and as the rubric
# document's Method section.
METHOD_LINES: list[str] = [
    "Marks run -2 to +2 per play, given only when the trait appears on the play.",
    "Trait grade = clamp(5 + 2.5 x mean of the marks, 0, 10). All-neutral marks give 5.0.",
    "Bands: 8.5-10 Elite NFL level; 7.0-8.4 NFL starter; 5.5-6.9 Fringe starter; 4.0-5.4 Backup; under 4.0 Liability.",
    "A trait grades only at 25+ charted plays. Below that it reports not enough evidence, never a low score.",
    "Film grade is the mean of the traits that qualify.",
]

# ── Charting calls ──────────────────────────────────────────────────
# The practical judgment layer (Kaedon, 2026-12-07): which plays get
# a mark, which stay blank, and which trait owns a rep. "global"
# renders above the position tabs; each position's lines render at
# the top of its tab, and all of them appear in the rubric document.
CHARTING_CALLS: dict[str, list[str]] = {
    "global": [
        "Mark 0 when the trait was tested and the rep was ordinary. Leave the trait blank when the play did not test it.",
        "A 0 counts toward the trait average. A blank does not count.",
        "Mark every play that tests a trait, including ordinary reps.",
        "Add a row only for plays he was on the field for. He was not on the field for the snap: no row.",
        "The Result field is recorded for context only. It is never scored.",
        "He engages his defender, wins the block, and the carrier is tackled at the line of scrimmage. Blocking: the mark for the block rep stands. The play result does not change it.",
        "His penalty was caused by a trait failing (holding because his man beat him; pushing off to separate). The failed trait: negative mark per the trait table.",
        "His penalty has no trait owner (false start, lining up wrong). All traits: blank.",
        "A penalty on another player does not change his marks. Mark each trait for the rep he played.",
        "A defender is called for holding him on a route. Route craft and separation: mark the rep per the trait table.",
        "Write who the penalty was on in the play's Notes.",
    ],
    "QB": [
        "Kneel-down or spike. All traits: blank.",
        "Designed run or scramble. Processing and reads: blank. Playmaking and mobility: mark the rep.",
    ],
    "RB": [
        "Pass play, he is not targeted. Result: 'Not involved'.",
        "He stays in to protect and a rusher enters his area. Pass protection: mark the rep.",
        "He stays in to protect and no rusher enters his area. Pass protection: blank.",
        "He screens a rusher with position and the rusher does not get past him. Pass protection: 0.",
        "A rusher gets past his position and reaches the QB's area. Pass protection: -1.",
        "A free rusher comes and he picks him up; the rusher does not reach the QB. Pass protection: +1.",
        "He releases and is targeted. Result: 'Target: caught' or 'Target: incomplete'. Receiving: mark the rep. Pass protection: blank.",
    ],
    "WR": [
        "He is a read in the progression, targeted or not, including late and dump options (drags, flats). Route craft and separation: mark the rep.",
        "Rub or pick route: he impedes a defender instead of running a route. Route craft and separation: blank.",
        "He makes contact that picks the defender on a rub or pick route. Blocking: mark the rep.",
        "Clear-out route: he runs a defender off to open a zone for a teammate. Route craft and separation: blank.",
        "He is a decoy on a designed run or a throw to the other side. Route craft and separation: blank.",
        "The route does not develop (sack, or the ball is out before his break). Route craft and separation: blank.",
        "Slant against heavy inside shade. Route craft and separation: mark the rep. The defender's shade does not change whether the rep counts.",
        "He stems outside, crosses the defender's face, and gets open inside against inside shade. Route craft and separation: positive mark per the trait table.",
        "He stems and works to cross the defender's face, the defender walls him off, and he does not get open. Route craft and separation: 0.",
        "He runs straight into the shade and never threatens outside. Route craft and separation: negative mark per the trait table.",
        "He gives up on the route before the throw. Route craft and separation: negative mark per the trait table.",
        "The play is checked out of pre-snap because of the coverage look, before the route runs. Route craft and separation: blank.",
        "Write the defender's shade in the play's Notes.",
        "Hands is graded on what his hands did, not on whether the catch was completed. The branch condition is whether the ball reached his hands.",
        "The DB bats the ball before it reaches his hands. Hands and contested catch: blank.",
        "He gets both hands on the ball and the DB knocks or rips it loose. Hands and contested catch: -1.",
        "He possesses the ball and gives it up to the DB's contact. Hands and contested catch: -2.",
        "The DB gets a hand on the ball at the catch point and he secures it and holds on. Hands and contested catch: +2.",
        "He secures the ball through contact and holds on, and the DB does not touch the ball. Hands and contested catch: +1.",
        "The ball reaches his hands, the DB does not touch the ball, and he drops it. Hands and contested catch: -2.",
        "He body-catches the ball. Hands and contested catch: -1.",
        "He double-catches the ball before securing it. Hands and contested catch: -1.",
        "The bobble does not change the Yards after catch mark. Yards after catch is graded on the run after possession only, the same as a clean catch.",
        "Underthrown ball. Ball tracking and body control: grade his adjustment. The quality of the throw is not part of his grade.",
        "He reads the underthrow early, throttles down, comes back to the ball, and boxes the DB out. Ball tracking and body control: positive mark per the trait table.",
        "He reads the underthrow late, drifts deep, and the DB undercuts him and plays the ball uncontested. Ball tracking and body control: negative mark per the trait table.",
        "The DB nearly intercepts the underthrow and the ball never reaches his hands. Hands and contested catch: blank.",
        "He fouls the DB to prevent the interception. All traits: blank. Write the foul in the play's Notes.",
        "Run play, he engages a defender. Result: 'Not targeted'. Blocking: mark the rep.",
        "Run play, he is on the far side and engages no one. No row for the play.",
        "A defender enters his area and he engages, positions, or screens the defender. Blocking: mark the rep.",
        "The ball goes to the other side and no defender enters his area. Blocking: blank.",
        "He screens a defender with position and the defender does not get past him. Blocking: 0.",
        "His screen seals the defender and the carrier runs through the lane the seal opened. Blocking: +1.",
        "The defender beats his position and gets past him. Blocking: -1.",
    ],
    "TE": [
        "Chip-and-release: he chips a defender before releasing. Inline blocking: mark the chip rep.",
        "After a chip-and-release, he becomes a read in the progression. Route running and separation: mark the rep.",
        "After a chip-and-release, he does not become a read in the progression. Route running and separation: blank.",
        "A defender enters his area at his edge and he engages, positions, or screens the defender. Inline blocking: mark the rep.",
        "The run goes to the other side and no defender enters his area at his edge. Inline blocking: blank.",
        "He screens a defender with position and the defender does not get past him. Inline blocking: 0.",
        "His screen seals the defender and the carrier runs through the lane the seal opened. Inline blocking: +1.",
        "The defender beats his position and gets past him. Inline blocking: -1.",
        "Hands is graded on what his hands did, not on whether the catch was completed. The branch condition is whether the ball reached his hands.",
        "The DB bats the ball before it reaches his hands. Hands and contested catch: blank.",
        "He gets both hands on the ball and the DB knocks or rips it loose. Hands and contested catch: -1.",
        "He possesses the ball and gives it up to the DB's contact. Hands and contested catch: -2.",
        "The DB gets a hand on the ball at the catch point and he secures it and holds on. Hands and contested catch: +2.",
        "He secures the ball through contact and holds on, and the DB does not touch the ball. Hands and contested catch: +1.",
        "The ball reaches his hands, the DB does not touch the ball, and he drops it. Hands and contested catch: -2.",
        "He body-catches the ball. Hands and contested catch: -1.",
        "He double-catches the ball before securing it. Hands and contested catch: -1.",
        "The bobble does not change the Yards after catch mark. Yards after catch is graded on the run after possession only, the same as a clean catch.",
        "Underthrown ball. TE has no ball-tracking trait: the adjustment itself gets no mark.",
        "The DB nearly intercepts the underthrow and the ball never reaches his hands. Hands and contested catch: blank.",
        "He fouls the DB to prevent the interception. All traits: blank. Write the foul in the play's Notes.",
    ],
}
