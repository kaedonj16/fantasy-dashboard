"""
Changelog entries for the fantasy dashboard.

Big things only (Kaedon, 2026-12-01): an entry is for a new feature, a
new surface, or a major rework. Small fixes, tweaks, polish and bug
fixes get NO entry, even when they are user-visible. When in doubt,
leave it out.

Release tiers (Kaedon, 2026-12-16): every entry is one of three tiers,
and the tier decides how loudly it ships.

- launch: a legit big launch, a new feature or surface (the Impact
  Tracker / War Room class). Set "tier": "launch". This is the ONLY
  tier that sends a push, and the only tier that gets the center-screen
  launch popup (once per user). If two features launch the same day,
  they ship as ONE launch entry: one push, one popup. Use "title" for
  the popup headline (e.g. "Impact Tracker is live", or "Impact
  Tracker and War Room are live" for a bundle) and, for a bundle, a
  "features" list of {"name", "desc", "link"} dicts, one per feature,
  so the popup can link to each one. A single launch needs no
  "features": the popup uses the entry's own text and link.
  A launch entry may also carry "image": a path to a real capture of
  the feature (a static asset under /static/images/), which the popup
  shows between the feature line and the CTA. The capture may be
  animated (a short WebP capture of the real UI); when it is, also carry
  "image_still", a still frame of the same capture, which the popup
  swaps in for reduced-motion users. Only entries that opt in show
  one; bundles and launches without a good capture omit it.
  Standing rule (Kaedon, 2026-12-17): every launch-tier entry should
  carry such a demo visual, captured from the real feature in use
  (real data, dummy team names in place of real usernames, an
  unhurried interaction with readable holds). The demo loops
  continuously for as long as the popup is open (an animated WebP
  carries loop count 0, i.e. infinite), and it closes back to its
  start so the loop is seamless. Any UI in the capture must match
  its approved mock.
  A launch entry may also carry "cta": the label on the popup's
  primary button. It defaults to "Open <feature name>"; set it when
  the feature lives inside another surface instead of at its own
  page (the Win % Graph lives in Matchups, so its button reads
  "View in Matchups").
  The entry's "link" (and each bundle feature's "link") must point
  at the exact surface where the feature lives (a deep link to that
  view), never a parent landing page: the Win % Graph link is
  "/weekly" (the Matchups view), not "/dashboard".
  A launch entry may also carry "live_at" (an ISO timestamp with a
  UTC offset): a timed launch. Until live_at the entry is invisible
  everywhere: no push (the notifier skips it before touching any
  marker or claim state), no popup, and no folded bell entry. Once
  live_at passes it ships as a normal launch; the hourly notification
  scheduler re-runs the notifier, so the push lands within an hour of
  live_at without waiting for an app boot. Use live_at for features
  that only work at a known moment (the Win % Graph only exists once
  games start, so its launch is timed for Sunday 11:30 AM ET, ahead of
  the 1 PM slate). To test a pending launch before it goes live, open
  the site signed in with ?launch_preview=1 in the URL: the popup for
  the not-yet-live launch entry shows immediately, and preview
  dismissals never write the seen key, so it can be re-tested freely
  and the real showing still fires at live_at.
- update: a notable change that is not a launch (a nav reorg, playoff
  mode switching on). This is the default when "tier" is absent: a
  bell entry only, no push, no popup.
- small: fixes and polish. No entry at all (the big-things-only rule
  above); never add one just to mark a tier.
"""

CHANGELOG = [
    {
        "date": "2026-12-31",
        "tag": "update",
        "title": "Dashboard hero: odds follow your playoff run",
        "text": "The dashboard hero odds now progress with your bracket: Semifinal Odds lead with Title Odds underneath in the first playoff round, Title Odds take over from the semifinals on, the tile hides if you missed the playoffs, and an eliminated team reads Title Odds 0%.",
        "link": "/dashboard"
    },
    {
        "date": "2026-12-31",
        "tag": "feature",
        "title": "Wrapped, retold as a story",
        "text": "Every Wrapped deck is now a flowing story: each deck plays out in story slides with animated lava grounds and full-slide wipes, and every points number counts everything a player scored while rostered, bench points included, so trade, draft and waiver verdicts finally match the real totals.",
        "link": "/history"
    },
    {
        "date": "2026-12-30",
        "tag": "update",
        "title": "My Leagues: smaller cards, honest banners",
        "text": "My Leagues cards are smaller so three fit on a row, and their playoff banners now come straight from the bracket: placement games read as places (5th Place, not Round 3), a decided final shows the final instead of a fake next-week matchup, and championship banners no longer go missing in private ESPN leagues.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-28",
        "tag": "update",
        "title": "Advanced Metrics: pick any weeks",
        "text": "The player Advanced tab now has week chips: tap or drag across any weeks, even non-consecutive ones like W5 plus W9-12, and the metrics and ranks rebuild over exactly those weeks.",
        "link": "/advanced-metrics"
    },
    {
        "date": "2026-12-28",
        "tag": "update",
        "title": "Panic Meter, now computed weekly",
        "text": "The Panic Meter board is now generated from real usage data every week: three-week trends in targets, carries and snaps, role flips, and matchup context, with injured players and fill-ins whose starter returned gated out. Every board freezes as published and grades itself on the next three weeks.",
        "link": "/guides/panic-meter-latest"
    },
    {
        "date": "2026-12-24",
        "tag": "update",
        "title": "ScoreZone, more compact",
        "text": "ScoreZone drops its second title bar on every screen: the week and live status now sit beside the league toggle, and matchup status rides inside the score strip, so the plays start higher up.",
        "link": "/scorezone"
    },
    {
        "date": "2026-12-24",
        "tag": "update",
        "title": "Autopilot now works the waiver wire",
        "text": "Autopilot in Auto mode now does waivers too, on every run: it fills spots left open by injuries, and when a free agent clearly outscores your starter at a spot, kickers and defenses included, it makes the swap for you.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-24",
        "tag": "feature",
        "text": "Three new guides are live: the dynasty offseason calendar, selling aging veterans before the cliff, and how rookie pick values move through the offseason. The prospect rankings, advanced metrics, and ROS rankings pages also gained fuller explanations of how their numbers work.",
        "link": "/guides"
    },
    {
        "date": "2026-12-23",
        "tag": "update",
        "title": "Draft grades, one scale",
        "text": "Team draft grades now use one letter scale everywhere, so a grade means the same thing on the Draft Database, the Teams page and your Draft Recap. Some team grades will shift a step or two, and startup recaps are now labelled startup instead of redraft.",
        "link": "/draft-database"
    },
    {
        "date": "2026-12-22",
        "tag": "update",
        "title": "Weekly Recap, redesigned",
        "text": "The Weekly Recap is rebuilt around the games: the header now sits in one slim navy hero with the week's headline and key numbers, a Playoff Odds card and Last 3 Form join the rail, standings carry PA and a Status column with the Playoff line in both tables, and in the playoffs the bracket moves to the front of the page and the scoreboard steps aside. A Luck check in Week at a Glance shows who won ugly and who got robbed. A League / My Team toggle in the hero switches to your own cut of the week: your matchup, your lineup review, and your standing, odds and form.",
        "link": "/dashboard"
    },
    {
        "date": "2026-12-22",
        "tag": "feature",
        "title": "Wrapped hold-to-pause, postseason recap",
        "text": "Wrapped slides now run 7 seconds each, with extra time when a bracket animation needs it, the bracket replays when you come back to it, and press-and-hold pauses any deck while the buttons fade away. My Season Wrapped also ends with your real postseason recount: playoffs, semifinals, championship games, and titles across your leagues.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-20",
        "tag": "feature",
        "tier": "launch",
        "title": "Win % Graph is live",
        "text": "Tap the win bar on any live matchup to open a graph of your win odds, moving play by play all game.",
        "link": "/weekly",
        "cta": "View in Matchups",
        "live_at": "2026-12-20T11:30:00-05:00",
        "image": "/static/images/win-graph-launch.webp",
        "image_still": "/static/images/win-graph-launch-poster.png"
    },
    {
        "date": "2026-12-20",
        "tag": "update",
        "text": "The Trade Database filter panel is cleaned up: both sides sit in one joined box with a swap button, the filter groups share one compact style, and sort now sits next to the results count. Selected players show as full rows with boxy headshots, which the trade rows now use too.",
        "link": "/trade-database"
    },
    {
        "date": "2026-12-20",
        "tag": "update",
        "title": "Live points in the Playoff Picture",
        "text": "The Playoff Picture bracket now shows live points while games are being played, with the leader in bold, and the phone bracket cards are more compact.",
        "link": "/standings"
    },
    {
        "date": "2026-12-19",
        "tag": "update",
        "text": "Target share now means the same thing everywhere on a player's card: his targets divided by his team's targets in the weeks he actually played, so the Team tab and his role label always agree and missed games no longer drag the number down.",
        "link": "/players"
    },
    {
        "date": "2026-12-19",
        "tag": "update",
        "text": "Player roles now describe the job inside a player's own team: a dominant room leader is an Alpha WR1, a close top two reads as a 1A and 1B pair, and a clear second option is a WR2 even on a high-volume team. The same room logic now applies at running back, tight end, and quarterback.",
        "link": "/players"
    },
    {
        "date": "2026-12-18",
        "tag": "update",
        "text": "Personal Season Wrapped adds an all-time head-to-head spectrum: every opponent plotted by your career record against them, from the team that has your number to your free wins.",
        "link": "/history"
    },
    {
        "date": "2026-12-17",
        "tag": "update",
        "title": "Kicker, defense and draft pick modals",
        "text": "Kickers and defenses now open full player modals with their own game logs and weekly ranks, and defenses add an NFL Rankings tab. Draft picks open a pick modal with value history, the pick class ladder, and recent trades.",
        "link": "/players"
    },
    {
        "date": "2026-12-15",
        "tag": "update",
        "text": "Once your league's playoffs start, the site switches to playoff mode: headline odds become Title Odds from the championship sim, Playoff Path becomes your bracket path, and a team on a bye sees the game that decides its next opponent instead of an empty matchup slot. Anywhere title odds are not available, Playoff Odds stay in place.",
        "link": "/"
    },
    {
        "date": "2026-12-14",
        "tag": "update",
        "text": "Navigation is reorganized: Stats is now Research, home to NFL Team Rankings, Advanced Metrics, and the Breakout Engine, and Awards, Graphs, and League History now live under League. Same pages, easier to find.",
        "link": "/nfl-teams"
    },
    {
        "date": "2026-12-14",
        "tag": "feature",
        "title": "Autopilot gets its own bell tab",
        "text": "Autopilot now has its own tab in the notification bell, next to Updates and ScoreZone, and its own section in Notification Settings where Autopilot Alerts can be turned off in one place.",
        "link": "/autopilot"
    },
    {
        "date": "2026-12-12",
        "tag": "feature",
        "title": "Value labels for every team",
        "text": "Teams pages now carry a value label for every team (like Contender, Rebuilder, or Aging Core, with a trait when one is earned), built from what the roster's dynasty value actually sits in. Tap a label to see the numbers behind it, and the full set is explained in the page legend.",
        "link": "/teams"
    },
    {
        "date": "2026-12-12",
        "tag": "feature",
        "text": "Value Profiles are live in player modals: a player can carry a plain-language profile and trait (like Blue Chip, Win-Now Vet, or Cliff Edge), so you can see at a glance who a player is for, contenders and rebuilders alike.",
        "link": "/players"
    },
    {
        "date": "2026-12-11",
        "tag": "feature",
        "text": "Prospect rankings now show real dynasty value and rookie ADP: once a prospect has a market price, the board leads with value, and the prospect card shows his value and ADP in both Superflex and 1QB.",
        "link": "/prospects"
    },
    {
        "date": "2026-12-11",
        "tag": "update",
        "title": "Recent Form stats in the card header",
        "text": "Recent Form in player modals now puts the last 5 average, high and low right in the card header. Hover or tap those stats for the total, the median, and the week and opponent of the high and low games.",
        "link": "/players"
    },
    {
        "date": "2026-12-11",
        "tag": "update",
        "title": "Draft Room assistant rail collapses",
        "text": "The Draft Room assistant rail now collapses and expands with a smooth animation, and the board's team headers are slimmer, so the board gets more room with one click.",
        "link": "/draft"
    },
    {
        "date": "2026-12-11",
        "tag": "update",
        "text": "The Draft Room board has the new split-column look: each team gets its own navy-headed column, player photos fill the left side of every pick cell, and a labelled strip at the bottom of the cell shows the pick score and value, or the pick's flag.",
        "link": "/draft"
    },
    {
        "date": "2026-12-11",
        "tag": "update",
        "title": "Draft Database boards, cleaner layout",
        "text": "Draft Database boards got a cleaner, denser layout and their pick grades were corrected: boards graded before the current grading model now show the current grades, so an elite season taken in the first round reads as the steal it was.",
        "link": "/draft-database"
    },
    {
        "date": "2026-12-11",
        "tag": "update",
        "text": "The guest homepage got a calmer, cleaner look: the animated background and live-values ticker are gone, the colors and spacing are unified, and the connect card's buttons finally fit on one line.",
        "link": "/"
    },
    {
        "date": "2026-12-11",
        "tag": "feature",
        "text": "My Season Wrapped is coming: one story deck for your whole season across every connected league, with your combined record, title odds ladder, biggest steal and bust, and the players you roster everywhere. It opens on My Leagues once Week 17 ends.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-10",
        "tag": "feature",
        "text": "Guides polls are live: in the Dynasty Outlook and Carnell Tate trade-poll guides you can now cast your own vote and see how other readers split. One vote per reader, results shown as percentages.",
        "link": "/guides/carnell-tate-trade-polls"
    },
    {
        "date": "2026-12-10",
        "tag": "feature",
        "text": "Next Steps now runs a playoff checklist in the run-up to the playoffs: it names the available defense that pairs with yours when yours has a weak playoff matchup, and calls out decoration to cut (a second kicker, a backup QB in 1QB, a second TE behind an elite TE) with the add the freed spot is for. On Waivers, kickers settle on one pick ranked by total Weeks 15-17 projection.",
        "link": "/waivers"
    },
    {
        "date": "2026-12-10",
        "tag": "feature",
        "text": "New in Guides: a fantasy playoff checklist, streaming defenses and kickers, the Panic Meter method, and usage over box score, plus the weekly editions collected as articles. The ROS rankings and trade calculator pages also gained help sections below the board on how to use them.",
        "link": "/guides"
    },
    {
        "date": "2026-12-10",
        "tag": "update",
        "text": "Every BR Fantasy email got a redesign: a cleaner layout that matches the site, a working button in Autopilot emails that takes you straight to your Autopilot page, and billing emails that show the amount and retry date when a payment fails.",
        "link": "/pricing"
    },
    {
        "date": "2026-12-10",
        "tag": "feature",
        "text": "Prospect report cards now put the grade in context: how often players with similar grades became top fantasy starters, where the grade sits inside its own class, and how it has moved over the season.",
        "link": "/prospects"
    },
    {
        "date": "2026-12-08",
        "tag": "update",
        "text": "Clinch Scenarios are easier to read: each team now leads with what it needs in plain language, with 1 seed and bye scenarios alongside the berth paths, and points tiebreaks spelled out when they are close enough to matter.",
        "link": "/standings"
    },
    {
        "date": "2026-12-08",
        "tag": "feature",
        "text": "League Activity now has a season picker: jump to any past season, or pick All time to see every trade and waiver claim in your league's history in one feed.",
        "link": "/activity"
    },
    {
        "date": "2026-12-08",
        "tag": "feature",
        "title": "Weekly Recap adds the Playoff Picture",
        "text": "The Weekly Recap now carries the Playoff Picture from Weekly Wrapped, and its Up Next preview adds the Game of the Week stakes, form and season series.",
        "link": "/weekly"
    },
    {
        "date": "2026-12-07",
        "tag": "feature",
        "text": "New Clinch Scenarios on Standings and in Playoff Path: see the exact results each team needs this week to clinch a playoff spot or a bye, and the results that would eliminate them.",
        "link": "/standings"
    },
    {
        "date": "2026-12-07",
        "tag": "feature",
        "title": "League picker with a default league",
        "text": "Opening the site now asks which league you want to view. Set a default league and opening goes straight to it every time.",
        "link": "/"
    },
    {
        "date": "2026-12-05",
        "tag": "update",
        "text": "Page titles got a cleanup: every page now opens with the same clear title, and the long text under them is replaced by just the context that matters, like the season, format, or last update.",
        "link": "/prospects"
    },
    {
        "date": "2026-12-05",
        "tag": "update",
        "title": "Homepage shows the live trade count",
        "text": "The homepage now shows the live count of real trades behind the trade values.",
        "link": "/"
    },
    {
        "date": "2026-12-05",
        "tag": "feature",
        "text": "New on Rookie Prospects: a Class Strength view that compares every draft class since 2016 band by band, so you can see which classes are top-heavy and which run deep.",
        "link": "/prospects"
    },
    {
        "date": "2026-12-05",
        "tag": "update",
        "text": "Prospect game logs now match the player game log: every season, with targets and catches per game, and Metric Breakdown bests show the season they came from.",
        "link": "/prospects"
    },
    {
        "date": "2026-12-05",
        "tag": "update",
        "text": "My Leagues full report now waits for your league scan to finish, and if one league cannot be checked it builds the report over the rest and names the league it missed.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-04",
        "tag": "update",
        "text": "The prospect board now leads with featured prospects; the full class is one tap away.",
        "link": "/prospects"
    },
    {
        "date": "2026-12-03",
        "tag": "feature",
        "text": "Introducing Autopilot, new for PRO members with an ESPN league: it sets your lineup on schedule and works waiver pickups for bye and injury coverage gaps, in Approve mode where every move waits for your tap or Auto mode where it runs on its own.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-02",
        "tag": "update",
        "text": "Autopilot page fixes: the guardrail controls line up cleanly on phones, activity times now show in Eastern time with rounded start scores, and flipping a guardrail like Waivers rebuilds the plan right away so the queue updates on the spot.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-02",
        "tag": "update",
        "text": "Autopilot waivers no longer wait for Tuesday: a coverage gap that shows up mid-week enters the waiver cascade the same evening, free-agent pickups are made right away in Auto mode, and Run now works the cascade too.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-02",
        "tag": "feature",
        "text": "Autopilot now works the waiver wire: turn on Waivers in a league's Autopilot guardrails and it files claims on Tuesday nights for bye and injury coverage gaps, then cascades to the next ranked target each evening until the spot is filled.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-02",
        "tag": "update",
        "text": "Prospect target maps now match the Roles tab: a heat map over the field with target share by zone, touchdown and big-play markers, and the summary strip. The Metric Breakdown is one compact line per metric on phones, and the target map sits above it.",
        "link": "/prospects"
    },
    {
        "date": "2026-12-02",
        "tag": "update",
        "text": "Autopilot activity now shows in your notifications bell: lineups it sets, moves waiting for your approval, and runs that need your attention each appear there with the league named.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-02",
        "tag": "new",
        "text": "Season and Weekly Wrapped get a bold new look with a League or Personal deck for every team in the league.",
        "link": "/history"
    },
    {
        "date": "2026-12-02",
        "tag": "feature",
        "text": "Autopilot now handles bye weeks and IR: when no rostered player can fill a starting slot, the plan names the coverage gap with a ranked list of pickup targets, and players who cannot play are moved to the IR slot (and healthy players activated off it) as part of the plan.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-02",
        "tag": "update",
        "text": "Autopilot now watches its own runs: if a scheduled Auto run ever misses its window, you get a push and an email naming the league and the window, and Run now on the league's Autopilot page can still set your lineup.",
        "link": "/portfolio"
    },
    {
        "date": "2026-12-02",
        "tag": "update",
        "text": "Draft Database is fixed and rebuilt for phones: the page had been loading blank, and now drafts start right at the top with filters behind one Filters button, loading cards while the list loads, and a retry if a load fails.",
        "link": "/draft-database"
    },
    {
        "date": "2026-12-01",
        "tag": "feature",
        "text": "Every matchup in the carousel now carries a game line: the favorite and spread, the moneyline, and the over/under, priced off the same simulation behind the win probability bar. Check it under the team names on any upcoming or live matchup.",
        "link": "/dashboard"
    },
    {
        "date": "2026-12-01",
        "tag": "new",
        "text": "Season Wrapped grew to a 15-slide story: a Season Timeline, Player Awards, Best Trade and Best Waiver Claims slides, three more Hardware awards, Front Office honors, and a History teaser for leagues with past seasons.",
        "link": "/history"
    },
    {
        "date": "2026-12-01",
        "tag": "update",
        "text": "The line under your record on the league dashboard now shows both your place in your division and your playoff seed in division leagues, so you can follow both races at a glance.",
        "link": "/dashboard"
    },
    {
        "date": "2026-11-30",
        "tag": "update",
        "text": "ScoreZone's header is compact: your matchup is a one-line score strip (tap to expand), Director is a single toggle, and views, filters, scope and appearance now live in one Settings popover, so games and plays start higher on the page.",
        "link": "/scorezone"
    },
    {
        "date": "2026-11-30",
        "tag": "feature",
        "text": "ScoreZone now shows punts and kickoffs: routine ones appear as a quick possession change line and animate on the field board, while return touchdowns, big returns, onside recoveries and turnovers on returns get their own special teams cards.",
        "link": "/scorezone"
    },
    {
        "date": "2026-11-30",
        "tag": "feature",
        "text": "League Awards now shows Top 5 Records: the five biggest weekly team scores and the five biggest single-player performances in your league, for all time or any season you pick. Rank badges across the site are now uniform medal chips for 1st, 2nd and 3rd.",
        "link": "/"
    },
    {
        "date": "2026-11-30",
        "tag": "feature",
        "text": "Advanced Metrics gains Weighted Tgt Share: target share adjusted for how much a team actually throws, so a big share on a run heavy team no longer ranks like the same share on a pass heavy one.",
        "link": "/advanced-metrics"
    },
    {
        "date": "2026-11-29",
        "tag": "feature",
        "text": "ScoreZone gains Director: turn it on and ScoreZone follows your lineup for you, moving to the game that matters most and showing what is on deck. Pick My Team, Follow, or Clutch Time, and pin or pause it any time.",
        "link": "/scorezone"
    },
    {
        "date": "2026-11-29",
        "tag": "update",
        "text": "My Leagues cards are one clean design again: Autopilot now shows as a slim status line on the card, and its Off, Approve and Auto control sits in one bar under your leagues that follows the league you are looking at.",
        "link": "/portfolio"
    },
    {
        "date": "2026-11-29",
        "tag": "feature",
        "text": "Prospect profiles gain red-zone and goal-line usage, third-down usage, air yards vs yards after the catch, game-script splits, and game-by-game consistency in the Metric Breakdown, wherever play data exists.",
        "link": "/prospects"
    },
    {
        "date": "2026-11-29",
        "tag": "feature",
        "text": "Prospect profiles for receivers and tight ends gain a target map: where a player's targets come from by depth and direction, built from validated play-by-play.",
        "link": "/prospects"
    },
    {
        "date": "2026-11-29",
        "tag": "update",
        "text": "Prospect cards now show metrics derived from play-by-play where the data exists, including explosive-run rates and stuff rate for running backs, plus team pass rate for context.",
        "link": "/prospects"
    },
    {
        "date": "2026-11-26",
        "tag": "update",
        "text": "The record at the top of your league dashboard now respects divisions like the standings do: it shows your division record too, and the rank under it is your place in your division.",
        "link": "/dashboard"
    },
    {
        "date": "2026-11-26",
        "tag": "update",
        "text": "Refreshing data now opens a popup the moment it starts, so you can see it working, watch it finish, and retry right there if it fails. Refresh is also faster everywhere: each page now reloads just its own data or the sections that changed, instead of rebuilding the whole page.",
        "link": "/dashboard"
    },
    {
        "date": "2026-11-25",
        "tag": "update",
        "text": "On phones, the league dashboard now has a Jump to bar and a Tools grid, so your matchup, waivers, trades and more are one tap away instead of a long scroll. Standings, activity and awards start tucked away and expand when you want them.",
        "link": "/dashboard"
    },
    {
        "date": "2026-11-24",
        "tag": "new",
        "text": "Prospect boards now go back through history: pick any draft class from 2016 on, or All, to see every class's grades and rankings, with past classes graded by the current model.",
        "link": "/prospects"
    },
    {
        "date": "2026-11-24",
        "tag": "update",
        "text": "The Breakout Engine board now splits its calls into Breaking Out and Confirming: Breaking Out flags players whose role is jumping before the points arrive, and Confirming tracks players already producing whose new role the engine expects to hold.",
        "link": "/breakouts"
    },
    {
        "date": "2026-11-24",
        "tag": "update",
        "text": "Prospect profiles are now a single report card: grade, projected NFL role, production chart, season lines, metric percentiles, comparables, and scouting notes on one scroll, no tabs.",
        "link": "/prospects"
    },
    {
        "date": "2026-11-19",
        "tag": "new",
        "text": "Start/Sit, Player Rankings and Rest of Season rows now show each player's role job next to his name, with a Contingent note when his production depends on an injured roommate.",
        "link": "/rankings/rest-of-season"
    },
    {
        "date": "2026-11-19",
        "tag": "new",
        "text": "Compare now reads roles, not just stats: every player gets a job title, role axes, a target map, a carry gap map, a role timeline, and his closest role matches across the league.",
        "link": "/compare"
    },
    {
        "date": "2026-11-18",
        "tag": "new",
        "text": "The home page is rebuilt around your Sunday: the live values ticker sits on top, your matchup, start/sit, ScoreZone, trade and Wrapped previews live in one tappable gallery, and connecting a league starts with one field.",
        "link": "/"
    },
    {
        "date": "2026-11-11",
        "tag": "new",
        "text": "Season Wrapped is rebuilt as an 11-slide story: the champion, their Road to the Title, league MVP, season records, the Hardware awards, final standings, and a Your Season slide built for your team.",
        "link": "/history"
    },
    {
        "date": "2026-11-10",
        "tag": "new",
        "text": "Weekly Wrapped adds a Playoff Picture slide down the stretch, calling out clinched and eliminated teams. The whole deck also gets a fresh look and plays full screen on phones.",
        "link": "/weekly"
    },
    {
        "date": "2026-11-10",
        "tag": "new",
        "text": "New Playoff Path tab on Standings: your magic number and earliest clinch, the games to root for this week, tiebreakers, and how every team's odds swing on a win or a loss.",
        "link": "/standings"
    },
    {
        "date": "2026-11-09",
        "tag": "new",
        "text": "Player Rankings now has a Rest of Season mode: every player ranked by projected production for the weeks left, with a Window toggle that splits the board into the full rest of season, the stretch run through Week 14, and the fantasy playoffs in Weeks 15 to 17.",
        "link": "/players"
    },
    {
        "date": "2026-11-08",
        "tag": "new",
        "text": "Search on mobile no longer opens to a blank page: it suggests your recent searches, top players, and shortcuts before you type. The page also no longer zooms in when you tap a text field on your phone.",
        "link": "/"
    },
    {
        "date": "2026-11-08",
        "tag": "new",
        "text": "Matchups: tapping a live drive bar now opens the game right there, with the full board, a box score Stats tab, and a Plays tab, instead of leaving for ScoreZone.",
        "link": "/weekly"
    },
    {
        "date": "2026-11-06",
        "tag": "new",
        "text": "Draft Database is here: browse completed Sleeper drafts from across the site, with full boards, biggest steals and busts, and ADP by segment.",
        "link": "/draft-database"
    },
    {
        "date": "2026-11-03",
        "tag": "new",
        "text": "Championship odds are here: a new Title column on Playoff Odds shows each team's chance to win it all, and the same number joins the Season Hub and team modal down the stretch.",
        "link": "/standings"
    },
    {
        "date": "2026-11-02",
        "tag": "new",
        "text": "Weekly Hub on phones is rebuilt compact: your matchup opens under a slimmer header with one row of five tabs, swipe-only previews, tighter board rows, and a slimmer bottom dock site-wide.",
        "link": "/weekly"
    },
    {
        "date": "2026-11-02",
        "tag": "new",
        "text": "Every league graph is rebuilt in the site's own chart style: the team radar is now bars against the league average, every team keeps one fixed color on every chart, and every point can be hovered or tapped for its exact numbers.",
        "link": "/graphs"
    },
    {
        "date": "2026-10-31",
        "tag": "new",
        "text": "Trade Calculator on phones: a slimmer header, flat full-width sides with running totals, and player chips that show headshots on phone and desktop.",
        "link": "/trade"
    },
    {
        "date": "2026-10-30",
        "tag": "new",
        "text": "Trade Calculator: the summary now grades the deal with a Trade Fit score from 0 to 10, adds a Your Lineup After block under Playoff Impact, and offers a one-tap Counter card when your side is light.",
        "link": "/trade"
    },
    {
        "date": "2026-10-30",
        "tag": "new",
        "text": "Player Rankings quick look: on desktop, hold your cursor on a player to see his 1QB and Superflex values, 30-day trend, last 3 game logs, and next matchup with the defense's Schedule Rankings ease rank, right at the row.",
        "link": "/players"
    },
    {
        "date": "2026-10-30",
        "tag": "update",
        "text": "Player Rankings, reworked: headshots lead every row, rank movement sits beside the rank, age joins position and team under the name, and the Dynasty / Redraft and 1QB / SF toggles sit beside the title.",
        "link": "/players"
    },
    {
        "date": "2026-10-30",
        "tag": "new",
        "text": "Pull to refresh in the app: on ScoreZone and the Weekly Hub, pull down from the top to refresh the scores in place. Your week, league and scroll position stay put.",
        "link": "/scorezone"
    },
    {
        "date": "2026-10-30",
        "tag": "feature",
        "text": "ScoreZone game boards get a field view: a perspective field in team colors with the current drive drawn as a trail of play dots, the first-down line, and a live drive summary. New plays animate in as they arrive, and a touchdown flashes the end zone.",
        "link": "/scorezone"
    },
    {
        "date": "2026-10-29",
        "tag": "update",
        "text": "League Health is redesigned around one health card: your score, its verdict and the four things driving it sit together at the top, with history as two compact trend lines.",
        "link": "/league_health"
    },
    {
        "date": "2026-10-29",
        "tag": "update",
        "text": "My Leagues cards are redesigned: your team name headlines each card, your record sits in a tinted band with standing and streak, your weakest and strongest rooms sit under it, and the whole card opens the league.",
        "link": "/portfolio"
    },
    {
        "date": "2026-10-29",
        "tag": "update",
        "text": "My Leagues: the Front Office full report is a real plan now, walking every open move in priority order with its reason and timing, plus a timeline of what runs before waivers and what locks at kickoff.",
        "link": "/portfolio"
    },
    {
        "date": "2026-10-28",
        "tag": "update",
        "text": "My Leagues: the Front Office board is rebuilt around clearing it. Marking a move Done fades it into a Show completed section with Undo, waiver adds name the player to drop, and dismissals now stick across refreshes.",
        "link": "/portfolio"
    },
    {
        "date": "2026-10-28",
        "tag": "update",
        "text": "League Awards is rebuilt around the season in front of you: a Title Race strip tracks the current season, league records are tiles with runner-up context, and the all-time standings add losses, points for and scoring average.",
        "link": "/awards"
    },
    {
        "date": "2026-10-27",
        "tag": "update",
        "text": "Weekly Hub: the matchup page is rebuilt around your game. Week Leaders run across the top, your matchup stays in view, and Scout is now a gameplan: the verdict, the calls that decide it, and their soft spots.",
        "link": "/"
    },
    {
        "date": "2026-10-27",
        "tag": "update",
        "text": "League Stats: the chart grid fits two columns only when each chart has room, and new charts join the page: Floor / Ceiling, Luck Delta, Scoring Heatmap, Form: Last 3 Weeks and Career Wins by Team.",
        "link": "/graphs"
    },
    {
        "date": "2026-10-27",
        "tag": "new",
        "text": "Notification center: the bell now opens your alerts, kept newest first with links straight to the league, next to the latest site updates. Settings save to your account, so they apply on every device.",
        "link": "/portfolio"
    },
    {
        "date": "2026-10-26",
        "tag": "update",
        "text": "Player game log: the ScoreZone tab in a player's card is now a timeline, with stat tiles up top, a chart of how the points built up play by play, and every play in game order with a running total.",
        "link": "/scorezone"
    },
    {
        "date": "2026-10-26",
        "tag": "update",
        "text": "Schedule Rankings: the page is now a straight rankings table. Compare every team's remaining schedule in the League view, or switch to My Team to see your players in the same order.",
        "link": "/schedule"
    },
    {
        "date": "2026-10-24",
        "tag": "new",
        "text": "Teams: competitive windows rebuilt. A new Powerhouse tier sits above Contender, Holding Pattern splits into Crossroads and Treadmill, and team cards can carry a roster shape tag like Deep, Top-Heavy or Pick-Loaded.",
        "link": "/teams"
    },
    {
        "date": "2026-10-14",
        "tag": "new",
        "text": "Meet your BR Assistant: tap the BR button in the corner of your dashboard and ask about your team. Start or sit, trade checks, buy, sell or hold, waiver targets and a plan for the week, every answer built from your league data with the numbers to back it up.",
        "link": "/"
    },
    {
        "date": "2026-10-14",
        "tag": "new",
        "text": "Teams: dynasty leagues now have a Dynasty / This Season toggle. Switch to This Season and every roster is re-ranked on this-season (redraft) value instead of dynasty value, grades and position ranks included, so you can see who is built to win right now. Switch back to Dynasty for the long view.",
        "link": "/teams"
    },
    {
        "date": "2026-09-30",
        "tag": "new",
        "text": "Lineup Lab: a brand new lineup simulator on the Start/Sit tab. It plays out your matchup thousands of times to give you a real win probability, floor and ceiling ranges for every starter, the best bench swaps, and a why breakdown for each spot. Optimize for the highest win chance or chase upside when you need a ceiling game. Find it in the Weekly nav menu, right under Waivers & Start/Sit.",
        "link": "/waivers?tab=lab"
    },
    {
        "date": "2026-09-24",
        "tag": "new",
        "text": "Front Office Report v2: the Season Hub report is now a structured, data-grounded team briefing instead of a prose-only memo. The card shows a verdict stamp, headline, key numbers, and your top move. The full report adds week-over-week changes, positional grades, trade targets with Trade Analyzer links, waiver targets, cut candidates, and a GM alert. Every number is computed, never invented.",
        "link": "/dashboard"
    },
    {
        "date": "2026-09-24",
        "tag": "new",
        "text": "Weekly Wrapped: the weekly hub now has story-style recap decks for your week, just like the Season Wrapped. Both can be shared with a public link, so league mates can watch without logging in.",
        "link": "/"
    },
    {
        "date": "2026-09-03",
        "tag": "new",
        "text": "Advanced Metrics: pick more than one season (2025 + 2024 + 2022, or any years we have). The board defaults to one row per player-season (Year column on). Switch to Combine for one row per player (rates volume-weighted, totals added). Controls are grouped: metric + seasons + search, then positions, then filters (team, sort, age, volume). In a player modal, tap extra year pills to combine only seasons that player actually has; Career still uses every year.",
        "link": "/metrics"
    },
    {
        "date": "2026-08-28",
        "tag": "new",
        "text": "Draft Cheat Sheet: Trends tab and Hist player cards. Trends shows position-wide historical top-12 rates (ADP, career, capital, age, usage) versus a typical player at that position. Hist opens a player's own mix of those buckets.",
        "link": "/draft/cheat-sheet"
    },
    {
        "date": "2026-08-24",
        "tag": "new",
        "text": "ADP Sources: Compare Sleeper, BR Fantasy, ESPN, MFL, and Yahoo ADP side by side in Player Rankings. Player modals show every available source on one range, with exact ADP values on hover and a Consensus built from all available sources.",
        "link": "/players"
    },
    {
        "date": "2026-08-12",
        "tag": "new",
        "text": "Draft Cheat Sheet: a printable, value-based draft board tuned to your league scoring, roster, and format, with players grouped into tiers. Open it during a live Sleeper draft or a mock from the Draft Room and it crosses off who is already gone.",
        "link": "/draft/cheat-sheet"
    },
    {
        "date": "2026-08-06",
        "tag": "new",
        "text": "Even It Out: When a deal favors one side, the Trade Calculator now suggests up to three players whose value best closes the gap. Click one to drop it onto the light side.",
        "link": "/trade"
    },
    {
        "date": "2026-07-13",
        "tag": "new",
        "text": "Start/Sit Advisor: every player now shows a boom-or-bust profile, with a floor-to-ceiling scoring range and a Steady, Balanced, Volatile, or Boom-or-bust read built from their weekly game-by-game scores (last season blends in until this year's sample fills out). Rows also surface live game conditions: the Vegas implied team total and a weather or venue chip (dome, cold, wind, rain). And the head-to-head Compare was rebuilt with one shared label per stat plus all of the new signals.",
        "link": "/waivers"
    },
    {
        "date": "2026-07-13",
        "tag": "new",
        "text": "Playoff Picture: the Playoff Odds now include an exact clinch and elimination outlook down the stretch. See who has clinched a berth or a first-round bye, who is mathematically eliminated (their row is struck through), who controls their own destiny, and the magic number of wins each team needs to clinch. It appears over the final five weeks or so of the regular season.",
    },
    {
        "date": "2026-06-24",
        "tag": "new",
        "text": "Draft Room: A full draft assistant with real-time pick tracking, best-available rankings, pick scoring, and post-draft grades. Run a mock for any format or connect directly to your live Sleeper draft. Supports rookie, startup, and redraft leagues with format-specific grading, team archetype detection, and a shareable draft summary card.",
        "link": "/draft"
    },
    {
        "date": "2026-06-17",
        "tag": "new",
        "text": "Rich link previews: Sharing a metrics graph, a trade card, or a team report card now unfurls with a real preview image of that exact card, generated on the server, instead of just the BR logo, on iMessage, Discord, X, and more.",
        "link": "/metrics"
    },
    {
        "date": "2026-06-17",
        "tag": "new",
        "text": "Advanced Metrics Graph: Plot any two (or three) efficiency metrics as a scatter chart directly from the Advanced Metrics page. Includes position presets for WR, RB, and TE, bubble sizing by a third stat, top-player labels, average crosshair lines, light/dark mode, and a BR watermark. Download the chart as a PNG or copy a shareable link that reopens the exact graph configuration.",
        "link": "/metrics"
    },
    {
        "date": "2026-06-13",
        "tag": "new",
        "text": "Player Modal: Advanced Metrics tab now shows positional ranks for every efficiency stat with position-group minimums (4+ games, 20+ carries, 15+ targets, 50+ pass attempts). Weekly Trends is here: see a sparkline, rolling average, and trend arrow for key stats across the season with a time filter to zoom in on any stretch of weeks.",
        "link": "/players"
    },
    {
        "date": "2026-06-11",
        "tag": "update",
        "text": "We've moved to brfantasyfootball.com. Same app, new home. Update your bookmarks!"
    },
    {
        "date": "2026-06-10",
        "tag": "feature",
        "text": "Advanced Metrics: Sort by any column, filter by team, and compare up to 4 metrics side by side. Pin players to keep them at the top of the leaderboard. Year-over-year trend arrows show at a glance whether a player improved or declined from last season.",
        "link": "/metrics"
    },
    {
        "date": "2026-06-09",
        "tag": "new",
        "text": "Share Card: Generate a shareable report card for any team in your league. Shows team grade, dynasty rank, dynasty value with picks, positional rankings, top players with ages, draft capital, and average roster age. Copy the link and send it to anyone. Find it under each team on the Teams page.",
        "link": "/teams"
    },
    {
        "date": "2026-06-08",
        "tag": "new",
        "text": "Advanced Metrics Leaderboard: See every player ranked by a single advanced metric: role score, snap share, target share, yards per carry, air yards, and more. Filter by position, search by name, and switch between seasons. Find it under the Players menu.",
        "link": "/metrics"
    },
    {
        "date": "2026-06-08",
        "tag": "new",
        "text": "Roster Filter: The Trade Calculator now lets you search from actual rosters. Enable Roster Filter to restrict each side's search to that team's real players and picks, auto-binding Team 2 the moment you add your first opponent asset.",
        "link": "/trade"
    },
    {
        "date": "2026-06-05",
        "tag": "new",
        "text": "Playoff Impact: The trade calculator now shows how any deal shifts your playoff odds, projected wins, PPG, top-3 draft pick odds, roster age, and prime years left. All stats are simulated live as you build the trade.",
        "link": "/trade"
    },
    {
        "date": "2026-05-29",
        "tag": "new",
        "text": "Trade Strategy: Archetype-driven suggestions for all four team profiles: Contending, Rebuilding, Consolidate, and Distribute. Each package shows exactly what leaves, what comes back, and how the deal shifts your Win %, playoff odds, and championship probability.",
        "link": "/trade?tab=suggestions"
    },
    {
        "date": "2026-05-28",
        "tag": "new",
        "text": "Schedule Assistant: See matchup difficulty for every player on your roster across any week range. Add or remove players, pick a window, and see how that defense stacks up against that position. Find it under the Players menu.",
        "link": "/schedule"
    },
    {
        "date": "2026-05-24",
        "tag": "new",
        "text": "Breakout Engine: Each candidate now includes historical peer comps drawn from genuine breakout seasons, vacated opportunity totals, and a confidence-adjusted projected PPG range.",
        "link": "/breakouts"
    },
    {
        "date": "2026-05-19",
        "tag": "new",
        "text": "Trade Suggestions: Trade Intel now suggests real trade packages adapted to your roster. See what players have actually been traded for your target, filter out untouchables, and load any package into the Trade Calculator in one click.",
        "link": "/trade?tab=suggestions"
    },
    {
        "date": "2026-05-15",
        "tag": "new",
        "text": "Rookie Draft Assistant: New Draft Board tab on the Prospects page. Analyzes your positional needs vs. the league, recommends 1–2 prospects per pick, shows ADP and grade per row, and tracks who you've drafted in the current session.",
        "link": "/prospects"
    },
    {
        "date": "2026-05-14",
        "tag": "new",
        "text": "Player Search: Search any player from the nav bar. Click the magnifying glass (or press Ctrl+K), type a name, and click a result to open their full player modal.",
        "link": "/players"
    },
    {
        "date": "2026-05-13",
        "tag": "new",
        "text": "Playoff Odds: See your chances of making the playoffs, earning a first-round bye, and winning the championship based on your roster and schedule on the Teams page.",
        "link": "/teams"
    },
    {
        "date": "2026-05-11",
        "tag": "new",
        "text": "Start/Sit Advisor: Weekly lineup recommendations on the Waivers page. Shows your starters, FLEX slot picks, and bench players ranked by projected points with opponent matchup adjustments.",
        "link": "/waivers"
    },
    {
        "date": "2026-05-11",
        "tag": "new",
        "text": "Waiver Wire: Ranked free agent targets on the Waivers page. Filter by position and see pickup signals.",
        "link": "/waivers"
    },
    {
        "date": "2026-05-02",
        "tag": "new",
        "text": "Draft Grades: New draft tab on the Teams page grades every rookie draft pick - ADP value, positional need, and best player available. View by team or by round. ADP sourced from real drafts in similar leagues when available.",
        "link": "/teams"
    },
    {
        "date": "2026-04-29",
        "tag": "new",
        "text": "League Superlatives: 10 all-time awards on the Awards page - Barely Breathing (most wins by <5 pts), Consistency King, Main Character, Bench Warmer MVP, Waiver Wire Demon, Playoff Riser, plus The Bridesmaid, Most Dominant, The Punching Bag, and Boom or Bust.",
        "link": "/awards"
    },
    {
        "date": "2026-04-25",
        "tag": "new",
        "text": "Historical Comparables: Rookie prospects now show historical player comps based on position, prospect score, and athletic profile. See how similar prospects performed in the NFL.",
        "link": "/prospects"
    },
    {
        "date": "2026-04-23",
        "tag": "new",
        "text": "Trade Outcome: New historical value analysis for past trades. Shows what players were worth at trade date vs current value to evaluate trade performance over time",
        "link": "/activity"
    },
    {
        "date": "2026-04-23",
        "tag": "new",
        "text": "Trade Database: Browse real dynasty trades from thousands of leagues, search by player name, filter by league type, and see actual trade packages.",
        "link": "/trade-database"
    },
    {
        "date": "2026-04-23",
        "tag": "new",
        "text": "Trade Intelligence: Advanced market analytics showing real trade frequency, market values, and momentum trends.",
        "link": "/trade-intel"
    },
    {
        "date": "2026-04-23",
        "tag": "new",
        "text": "Roster Grades: AI-powered roster evaluation with letter grades based on positional strength, age curves, and championship probability.",
        "link": "/teams"
    },
    {
        "date": "2026-04-23",
        "tag": "new",
        "text": "Roster Archetypes: Identify your team's competitive window: Win-Now Window, Rising Contender, 2-3 Year Window, Full Rebuild, or Retooling.",
        "link": "/teams"
    },
    {
        "date": "2026-04-18",
        "tag": "new",
        "text": "Live NFL News: Player modals now show real ESPN headlines for each player. Activity page includes a live NFL news feed with the latest league headlines.",
        "link": "/activity"
    },
    {
        "date": "2026-04-18",
        "tag": "new",
        "text": "Trade Targets: Trade Calculator sidebar shows position-gap-based trade targets for your roster-identifies what you need most and which players to target by owner.",
        "link": "/trade"
    },
    {
        "date": "2026-04-18",
        "tag": "new",
        "text": "Roster Intel: Team analytics now includes a Roster Intel tab with per-player signals - Core, Sell High, Buy Window, Breakout Hold, and Cut recommendations based on value trends and age curves.",
        "link": "/teams"
    },
    {
        "date": "2026-04-18",
        "tag": "new",
        "text": "Waiver Wire Targets: Offseason waiver recommendations ranked by pickup score - combines value, 7-day trend, breakout signals, and age-prime windows to surface the best available adds.",
        "link": "/trade"
    },
    {
        "date": "2026-04-17",
        "tag": "new",
        "text": "Team Analytics: Beat the Market portfolio analytics showing 30-day value changes compared to league average, plus new graphs and charts showing portfolio value trends. See which teams are gaining or losing value with key mover breakdowns.",
        "link": "/teams"
    },
    {
        "date": "2026-04-15",
        "tag": "feature",
        "text": "Player Comparison: Compare any two players with position-specific stats and metrics. See how players stack up with relevant comparisons for their positions.",
        "link": "/dashboard"
    },
    {
        "date": "2026-04-09",
        "tag": "new",
        "text": "Rookie Rankings: Full prospect evaluation system: production, athleticism, draft capital, and dynasty value for the active draft class",
        "link": "/prospects"
    },
    {
        "date": "2026-04-09",
        "tag": "new",
        "text": "Player Rankings: New dedicated page with searchable, filterable player rankings: filter by position (multi-select), league format, team count, and sort by rank, value, age, or positional rank",
        "link": "/players"
    },
    {
        "date": "2026-04-09",
        "tag": "new",
        "text": "Breakouts Page: Dedicated dashboard for breakout candidates with opportunity projections and scoring",
        "link": "/breakouts"
    },
    {
        "date": "2026-04-01",
        "tag": "feature",
        "text": "Advanced Metrics: View role scores, snap share, and efficiency stats in player modals",
        "link": "/dashboard"
    },
    {
        "date": "2026-04-01",
        "tag": "feature",
        "text": "Dark Mode: Toggle between light and dark themes with your preference saved automatically",
        "link": "/dashboard"
    },
    {
        "date": "2026-03-31",
        "tag": "feature",
        "text": "Player & team modals: click any player or team to view detailed stats and roster info.",
        "link": "/dashboard"
    },
    {
        "date": "2026-03-30",
        "tag": "new",
        "text": "Offseason Breakouts: Identifies dynasty breakout candidates before the season starts based on roster changes",
        "link": "/trade"
    },
    {
        "date": "2026-03-30",
        "tag": "feature",
        "text": "Trade Calculator: Shareable trade links - copy and send trades to league mates instantly",
        "link": "/trade"
    },
    {
        "date": "2026-03-27",
        "tag": "new",
        "text": "Team Reports: the AI-powered Front Office Report analyzes your roster, trade opportunities, and league standings",
        "link": "/dashboard"
    },
    {
        "date": "2026-03-26",
        "tag": "new",
        "text": "Trade Calculator: AI analysis now personalizes to your roster and team direction",
        "link": "/trade"
    },
    {
        "date": "2026-03-25",
        "tag": "new",
        "text": "History Page: Generate AI season recaps personalized to your team's storyline",
        "link": "/history"
    },

]
