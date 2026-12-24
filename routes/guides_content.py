"""Original long-form dynasty strategy guides.

This is the crawlable publisher-content layer AdSense reviewers (and search
engines) use to judge the site. Each entry is unique editorial copy, not a
thin wrapper around a tool. Keep bodies in HTML that matches the static-page
style used by ``routes/public_bp.py``.
"""
from __future__ import annotations

GUIDE_AUTHOR_NAME = "hoodiekj"
GUIDE_AUTHOR_URL = "https://youtube.com/@hoodiekj"
# Legacy shared stamps. Guide records now carry their own per-article
# "published" / "updated" literals (the values these constants always
# resolved to), so new guides can carry real individual dates. The first
# six guides keep the site's declared published date of 2026-06-15 (the
# GUIDE_PUBLISHED value in place since the guides were first committed);
# every guide's updated date is 2026-10-02, the Tier 2 deepening date.
# Do not invent varied dates for the legacy guides: 2026-10-02 is the
# only verified update date they have. These constants stay defined for
# any importer that still references the shared stamps.
GUIDE_PUBLISHED = "2026-06-15"
GUIDE_UPDATED = "2026-10-02"

# Index grouping order (guides index renders one section per category,
# in this order; categories with no guides are skipped).
GUIDE_CATEGORY_ORDER = [
    "Trade Case Studies",
    "Inside the Model",
    "Market Movement",
    "Roster Construction",
    "Weekly Decisions",
    "Guides",
]

# Short chip label + chip background per category, used on index cards.
# The article header chip carries the full category name instead.
GUIDE_CATEGORY_CHIPS = {
    "Trade Case Studies": ("Case Study", "#38bdf8"),
    "Inside the Model": ("Model", "#a78bfa"),
    "Market Movement": ("Market", "#fbbf24"),
    "Roster Construction": ("Roster", "#4ade80"),
    "Weekly Decisions": ("Weekly", "#f472b6"),
    "Guides": ("Guide", "#94a3b8"),
}

# Read time is computed from each article's actual word count at this
# reading speed, rounded to the nearest minute with a 1 minute floor.
READ_TIME_WPM = 200

GUIDES = {
    "dynasty-trade-value": {
        "title": "How Dynasty Trade Value Works",
        "summary": "What a dynasty trade value actually measures, why it differs from "
                   "redraft rankings, and how to read the numbers behind a deal.",
        "published": "2026-06-15",
        "updated": "2026-10-02",
        "category": "Inside the Model",
        "body": """
            <p>
              Every player in a dynasty league carries a <strong>trade value</strong>: a
              single number meant to capture what that player is worth in the open market
              of league-to-league trades. It is not a redraft ranking. A redraft ranking
              answers &ldquo;who scores the most points this season?&rdquo; A dynasty value
              answers &ldquo;what would the rest of the league actually give up to acquire
              this player, accounting for age, contract, expected production, and
              long-term outlook?&rdquo;
            </p>
            <p>
              That distinction is why a 23-year-old breakout receiver can out-value a
              30-year-old running back who scores more points <em>right now</em>.
              Dynasty rosters are held for years, so the market prices in the runway a
              player has left, not just this week&rsquo;s box score.
            </p>
            <h2 class="static-section-title">The market, not the ranking</h2>
            <p>
              Redraft rankings are ordinal: they list players in order. Dynasty value is
              cardinal: a number you can add, subtract, and compare across positions. A
              ranking can call a 25-year-old receiver WR14 and a 29-year-old WR15 while
              the values read 40 and 24. The ranking shrugs at the gap; the values say
              one costs nearly twice as much.
            </p>
            <p>
              Cardinal numbers are what make trades work: a 40 plus a 12 on one side
              against a 30 plus a 20 on the other, a rookie pick priced the same way as
              a veteran. None of that is possible with &ldquo;WR14 versus WR15.&rdquo;
            </p>
            <p>
              The common beginner mistake is treating a value as a verdict on who is
              &ldquo;better.&rdquo; It is a price tag written by the market. A 24-year-old
              WR2 coming off back-to-back top-20 finishes might carry a 45 on three or
              four projected good years, while a 28-year-old RB with one year left of
              elite production carries a 38 despite outscoring him weekly. The market is
              charging less for a shorter runway, not calling the running back worse.
            </p>
            <h2 class="static-section-title">What goes into a value</h2>
            <p>
              A good dynasty value blends several inputs rather than relying on any
              single source:
            </p>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Consensus market data</strong>: where the crowd of dynasty
                  managers is actually pricing a player. Startup ADP, recent trade
                  results, and public rankings all describe a market, but none of them
                  is the market alone. See
                  <a href="/guides/adp-vs-trade-value">ADP vs trade value</a>.</li>
              <li><strong>Recent on-field production</strong>: usage, efficiency, and
                  role, which move a player&rsquo;s stock week to week. A three-game
                  spike in yards is less informative than a three-game spike in snaps
                  and targets. Yards can be luck. Snaps are a job.</li>
              <li><strong>Age and position curve</strong>: running backs decline early,
                  while wide receivers and quarterbacks hold value far longer. A
                  27-year-old WR and a 27-year-old RB are not in the same phase of
                  their careers. Details in
                  <a href="/guides/positional-aging-curves">positional aging curves</a>.</li>
              <li><strong>Situation</strong>: target share, depth-chart competition, and
                  team context that shape future opportunity. A talented player in a
                  crowded room is priced differently from the same talent with a clean
                  path to snaps.</li>
            </ul>
            <h2 class="static-section-title">Calibrated daily, guarded against noise</h2>
            <p>
              BR Fantasy recalculates these inputs daily and calibrates against
              observed dynasty prices, with guardrails so one noisy week cannot send a
              veteran from a third-round startup pick to a first. A single 30-point game
              moves the needle; it does not rebuild it.
            </p>
            <p>
              The guardrails matter most in two spots. Veterans should not lose a fifth
              of their value on one bad game, because the market does not trade them
              that way. Breakouts should move, but the full repricing waits for the
              role behind the box score: rising snap share and target share over
              several weeks. The <a href="/breakouts">breakout board</a> tracks that gap
              between production and opportunity.
            </p>
            <p>
              Browse calibrated values on the
              <a href="/rankings/dynasty">dynasty rankings</a> page or the full
              <a href="/dynasty-trade-value-chart">dynasty trade value chart</a>.
            </p>
            <h2 class="static-section-title">How to read a number on the chart</h2>
            <p>
              A value is a <em>relative</em> price, not a prediction of next
              week&rsquo;s points. Compare players to each other, not to a fantasy of
              what the number &ldquo;should&rdquo; be. A 42 and a 28 is a meaningful
              gap; a 42.1 and a 41.8 is noise. Round ruthlessly and save your attention
              for gaps that are actually tradeable.
            </p>
            <p>
              When two players sit in the same band, the decision is about fit: age,
              position need, and whether you are
              <a href="/guides/contending-in-dynasty">contending</a> or
              <a href="/guides/dynasty-rebuild-strategy">rebuilding</a>. A 36-valued
              receiver and a 36-valued running back are the same price and completely
              different purchases: the contender buys the running back&rsquo;s next ten
              games, the rebuilder buys the receiver&rsquo;s next four years.
            </p>
            <p>
              Watch movement, not just the snapshot. The
              <a href="/top-movers">top movers</a> page is where a value becomes a
              trading window: a player falling on usage is a different kind of dip than
              one who scored 4 points on 90% of snaps. Check
              <a href="/guides/reading-advanced-metrics">advanced metrics</a> before
              you decide the market is wrong.
            </p>
            <h2 class="static-section-title">Format and scoring move the number</h2>
            <p>
              Most dynasty leagues are either single-quarterback (1QB) or Superflex,
              and a player&rsquo;s value can change dramatically between formats.
              Quarterbacks are far more valuable in Superflex because you can start two
              of them, so always use Superflex values there: 1QB numbers badly
              under-rate every passer. We cover this in depth in
              <a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a>.
            </p>
            <p>
              Scoring moves the number too. Tight-end premium, full PPR, and long-score
              bonuses change which archetypes the market pays up for. A value is only
              useful if it was built for a league like yours: if your league pays extra
              for tight ends, start with
              <a href="/guides/te-premium-leagues">TE premium strategy</a> before
              treating a 1-PPR chart as gospel.
            </p>
            <h2 class="static-section-title">A worked example: pricing an offer</h2>
            <p>
              Say you are a contender and a league-mate offers his 22-year-old WR3,
              whose snap share has climbed five straight weeks, plus a mid first-round
              rookie pick, for your 28-year-old RB with one year left of elite
              production. Check both sides on the
              <a href="/dynasty-trade-value-chart">value chart</a> with your
              format&rsquo;s settings: if the running back is a 38, the young receiver
              a 30, and a mid first a 25, the raw math favors the package.
            </p>
            <p>
              Second, check direction on <a href="/top-movers">top movers</a> and the
              role on the <a href="/metrics">advanced metrics page</a>: is the receiver
              rising on usage or on one touchdown-heavy game? Third, match the deal to
              your timeline. The contender takes the package only if the receiver can
              start this year; the rebuilder takes it even if the raw math were
              slightly short, because the running back&rsquo;s 38 expires with the
              season.
            </p>
            <h2 class="static-section-title">What a value is not</h2>
            <p>
              It is not a projection, a start/sit grade, or a guarantee that a trade
              will &ldquo;win.&rdquo; It does not know you already have three receivers
              and zero running backs, or that your league mates refuse to trade
              first-round picks in-season. That is why the
              <a href="/trade">trade calculator</a> exists: it applies the same values
              to both sides of a deal and leaves room for you to judge fit. For a
              step-by-step process, see
              <a href="/guides/evaluating-a-trade">how to evaluate a dynasty trade</a>.
            </p>
            <div class="highlight-box">
              Bottom line: a dynasty value is a market estimate, not a law. Use it as
              the starting point for a negotiation, then adjust for your roster&rsquo;s
              timeline and needs.
            </div>
        """,
    },
    "superflex-vs-1qb": {
        "title": "Superflex vs 1QB: Why the Same Player Has Two Values",
        "summary": "Quarterbacks dominate Superflex leagues. Here's how values shift between "
                   "formats and how to avoid badly mispricing a trade.",
        "published": "2026-06-15",
        "updated": "2026-10-02",
        "category": "Roster Construction",
        "body": """
            <p>
              The single biggest factor in a player&rsquo;s dynasty value, bigger than age,
              bigger than last week&rsquo;s stat line, is often just your league format.
              In a <strong>single-quarterback (1QB)</strong> league you start one QB. In a
              <strong>Superflex</strong> league you can start a second quarterback in a flex
              spot, which makes the position enormously more valuable.
            </p>
            <h2 class="static-section-title">Why quarterbacks explode in Superflex</h2>
            <p>
              There are only 32 starting NFL quarterbacks, and in a 12-team Superflex
              league up to 24 of them can be in starting lineups every week. That
              scarcity means even mid-tier starters carry real weight, and the elite
              young passers become the most valuable assets in the entire player pool,
              frequently worth more than any running back or receiver.
            </p>
            <p>
              The reason is replacement level. When 24 passers are starting, the waiver
              wire is roughly the 25th-best quarterback, and he scores meaningfully
              fewer points than the 18th. Every startable passer you roster is points
              your opponents cannot have. That is why Superflex startup drafts see
              quarterbacks fly off the board in a way that shocks 1QB-only managers.
            </p>
            <h2 class="static-section-title">The 1QB world: passers are replaceable</h2>
            <p>
              In 1QB, the opposite is true: you only need one quarterback, streamable
              options are everywhere, and so the position is heavily discounted. Top-tier
              wide receivers and running backs sit at the top of 1QB value charts instead.
            </p>
            <p>
              This is not disrespect for the position. It is math. If only 12 quarterbacks
              start and the 13th through 18th sit on benches and waivers scoring within
              a few points of the 10th, then paying a premium for QB5 over QB14 buys you
              very little. The same draft capital spent on a young WR1 buys a positional
              advantage that actually shows up in the standings.
            </p>
            <h2 class="static-section-title">The scarcity math, in plain terms</h2>
            <p>
              If 12 teams each start one quarterback, the 13th-best passer is a backup.
              If 12 teams each start two, the 20th-best passer is still a weekly starter.
              That second cohort, the passers ranked roughly 18th to 24th in a given
              year, is where Superflex leagues are won and 1QB leagues barely notice.
            </p>
            <p>
              Think of it as a cliff. In 1QB, the cliff sits behind QB12 and almost
              nobody cares, because everyone already has a starter. In Superflex, the
              cliff sits behind QB24 and everyone cares, because the team starting QB25
              in the flex is spotting the field several points a week. That weekly
              deficit is why the market prices the 20th-best passer like a low-end WR1
              in Superflex and like a bench stash in 1QB.
            </p>
            <h2 class="static-section-title">The practical trap: the wrong format&rsquo;s numbers</h2>
            <p>
              The most common dynasty trade mistake is using the wrong format&rsquo;s
              values. Picture a Superflex league where you are offered a young WR2 for
              your QB2, a passer in that 18-to-24 band. On a 1QB chart, the receiver
              might be a 30 and the quarterback an 18. You would think you are winning
              the deal.
            </p>
            <p>
              On a Superflex chart, that same quarterback might be a 34. You would be
              trading a weekly starter at the scarcest position for a flex receiver,
              and your lineup would have a hole at the exact spot that is hardest to
              fill. Always confirm which format a value reflects before you commit. On
              the <a href="/rankings/dynasty">dynasty rankings</a> you can view values
              for the format your league uses, and the
              <a href="/trade">trade calculator</a> lets you toggle Superflex so both
              sides of a deal are priced correctly.
            </p>
            <h2 class="static-section-title">How the rest of the board moves</h2>
            <p>
              Superflex does not only inflate quarterbacks. It compresses everyone
              else. Elite running backs and receivers still matter, but they occupy a
              smaller share of total league value because so much of the pie is locked
              in the passer market. In practical terms:
            </p>
            <ul style="margin-left:20px; line-height:1.8;">
              <li>A top-five Superflex quarterback often costs what a top-three 1QB
                  skill player costs. Do not &ldquo;feel&rdquo; that as a rip-off; it
                  is the format working.</li>
              <li>Mid-round startup running backs are relatively cheaper in Superflex,
                  because managers spent early capital on passers. That is a feature
                  if you are
                  <a href="/guides/startup-draft-guide">building a startup</a> around
                  depth.</li>
              <li>Rookie firsts still matter, but a late first that projects as a
                  quarterback with a path to starting is Superflex gold and 1QB noise.
                  See <a href="/guides/rookie-draft-strategy">rookie draft strategy</a>.</li>
              <li>Veteran passers hold value longer in Superflex: a 32-year-old starter
                  is a real asset because his replacement costs a fortune. In 1QB he is
                  a cheap stabilizer. More on the age side in
                  <a href="/guides/positional-aging-curves">positional aging curves</a>.</li>
            </ul>
            <h2 class="static-section-title">Roster construction and in-season trading</h2>
            <p>
              In Superflex, quarterback depth is not a luxury, it is insurance. One
              injury can turn a contender into a team starting a backup in the flex.
              Holding three startable passers is a common, rational strategy; holding
              five is usually dead capital unless you plan to sell into a QB-starved
              league. In 1QB, a second quarterback is a handcuff, not a cornerstone.
            </p>
            <p>
              Quarterbacks are also trade currency. In a Superflex league where two or
              three teams are starting shaky QB2s, your third startable passer is worth
              more in trade than on your bench. Shop him to the desperate, not to the
              comfortable. And when you are offered a &ldquo;fair&rdquo; deal that sends
              your QB2 for a young receiver, ask what your lineup looks like in week 14
              if your QB1 misses time. The
              <a href="/guides/evaluating-a-trade">trade evaluation process</a> exists
              for exactly this kind of format-aware check, not just adding the numbers.
            </p>
            <h2 class="static-section-title">Quick checklist before any quarterback trade</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Confirm the format toggle</strong> on every number you cite:
                  <a href="/trade">trade calculator</a>,
                  <a href="/dynasty-trade-value-chart">value chart</a>, and
                  <a href="/rankings/dynasty">rankings</a> all need to match your
                  league.</li>
              <li><strong>Count your startable passers after the deal</strong>, not just
                  the value gained. In Superflex, dropping from three to two is a risk
                  you should get paid for.</li>
              <li><strong>Price the second cohort, not the stars.</strong> The 18-to-24
                  passers are where most Superflex trades are actually decided.</li>
              <li><strong>Match the move to your window.</strong> A
                  <a href="/guides/contending-in-dynasty">contender</a> rents veteran
                  passers; a
                  <a href="/guides/dynasty-rebuild-strategy">rebuilder</a> collects
                  young ones with paths. For how the numbers themselves get built, see
                  <a href="/guides/dynasty-trade-value">how dynasty trade value works</a>.</li>
            </ul>
            <div class="highlight-box">
              Rule of thumb: in Superflex, treat startable quarterbacks as premium
              assets. In 1QB, let the other manager overpay for them.
            </div>
        """,
    },
    "reading-advanced-metrics": {
        "title": "Reading Advanced Metrics: A Fantasy Manager's Guide",
        "summary": "Target share, air yards, snap counts, red-zone usage and more, what "
                   "each metric tells you and which ones actually predict fantasy points.",
        "published": "2026-06-15",
        "updated": "2026-10-02",
        "category": "Inside the Model",
        "body": """
            <p>
              Box-score stats tell you what already happened. <strong>Advanced
              metrics</strong> tell you whether it is likely to keep happening. They
              separate players who are producing because of genuine, repeatable
              opportunity from those riding unsustainable efficiency or touchdown luck.
            </p>
            <p>
              Picture two receivers after week 4. One just posted a 40-point game but
              owns a 12% target share on the season. The other has never cracked 15
              points but owns a 30% target share. The box score says the first player
              is better. The metrics say the second one is the player to own. Here is
              how to read the numbers that matter.
            </p>
            <h2 class="static-section-title">The one mental model: opportunity is sticky, efficiency is not</h2>
            <p>
              Almost every advanced metric falls into one of two buckets.
              <strong>Opportunity metrics</strong> describe what a player is asked to
              do: snaps, routes, targets, carries, red-zone looks.
              <strong>Efficiency metrics</strong> describe how well he did it: yards per
              touch, yards per route run, catch rate, yards after catch.
            </p>
            <p>
              Opportunity is mostly a coaching decision, and coaching decisions repeat.
              A player running 90% of his team&rsquo;s routes through four weeks is very
              likely to run a similar share in week 5. Efficiency is mostly a product
              of defense, game script, and luck, and it bounces constantly. A back can
              average 6.5 yards per carry for a month and 3.9 the next with no change in
              his role.
            </p>
            <p>
              The hierarchy is simple: weight opportunity heavily, treat efficiency as
              context, and distrust any hot streak that is not backed by a role.
              Everything below is that principle applied to the metrics you will
              actually use.
            </p>
            <h2 class="static-section-title">Opportunity metrics: the five to memorize</h2>
            <p>
              If you only track five numbers, make them these:
            </p>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Target share.</strong> The percentage of his team&rsquo;s
                  targets a receiver or tight end earns. A share climbing from 15% to
                  25% over a month is a role being handed to someone in real time, and
                  one of the strongest leading indicators in fantasy.</li>
              <li><strong>Snap share and route participation.</strong> How often the
                  player is on the field, and for receivers, how often he is actually
                  running routes. Low snap share caps a ceiling no matter how efficient
                  a player looks. A part-time player cannot be a full-time producer.</li>
              <li><strong>Air yards.</strong> The total downfield distance of a
                  player&rsquo;s targets. High air yards with low catch totals means a
                  high-value role before the catches show up. It is one of the earliest
                  signals that a breakout is coming.</li>
              <li><strong>Red-zone usage.</strong> Touches and targets inside the 20.
                  Red-zone volume drives touchdowns, the most volatile and most valuable
                  source of fantasy points. A player earning red-zone looks every week
                  is one matchup away from a spike.</li>
              <li><strong>Backfield share.</strong> A running back&rsquo;s share of his
                  team&rsquo;s carries plus targets. Count touches, not just carries: a
                  back with 12 carries and 5 targets is in a better role than a back
                  with 15 carries and none.</li>
            </ul>
            <h2 class="static-section-title">Efficiency metrics: useful context, never gospel</h2>
            <p>
              Yards per route run, yards after catch, yards per touch, and catch rate
              describe how well a player converts opportunity into production. They are
              useful for exactly one job: telling you whether a player&rsquo;s scoring
              pace is supported by how he plays, or whether it is a house built on sand.
            </p>
            <p>
              The failure mode is reading efficiency as talent. A running back who is
              95th percentile in yards per carry but 20th percentile in snap share is
              not a league-winner in disguise. He is a change-of-pace back having a hot
              month on limited touches, and the moment his workload grows, the
              efficiency almost always falls back toward average. Flip it: a receiver
              at the 40th percentile in yards per route run but the 90th percentile in
              target share is a volume earner whose floor is safer than the
              efficiency-first scouts admit. Buy the role, not the rate.
            </p>
            <p>
              Catch rate looks like a skill stat but is mostly a role stat: slot
              receivers will always catch more than deep threats, and a falling catch
              rate often just means deeper targets, which is good for fantasy. Compare
              within a role and within a player&rsquo;s own history, never across roles.
            </p>
            <h2 class="static-section-title">The two patterns that make decisions</h2>
            <p>
              You do not need twenty metrics. You need to recognize two shapes in the
              data.
            </p>
            <p>
              <strong>Rising opportunity, lagging output: buy.</strong> Snaps climbing,
              target share climbing, red-zone role growing, but the fantasy points have
              not caught up yet. This is the cheapest a good player ever gets, because
              your league-mates are still pricing the box score. It is exactly the gap
              the <a href="/breakouts">breakout engine</a> is built to surface, and you
              can dig into the underlying numbers for any player on the
              <a href="/players">player database</a>.
            </p>
            <p>
              <strong>Output running ahead of opportunity: sell.</strong> The points are
              there but the snaps, targets, and red-zone looks are not. This is the
              classic <a href="/guides/buy-low-sell-high">sell-high</a> candidate.
              Touchdowns cluster, markets overfit to the last four games, and the
              metrics keep you honest when the box score is screaming that a part-time
              player is a star.
            </p>
            <h2 class="static-section-title">Sample size: when a trend is tradeable</h2>
            <p>
              One week of 22% target share is a headline. Six weeks of 22% target share
              is a role. Early-season usage is noisy because coaching staffs are still
              sorting personnel, so by week six snap and target shares have usually
              settled enough to trade on with confidence. At week 4, treat the numbers
              as directional: act on two or three weeks of a trend if the depth-chart
              story matches, but do not pay full price for a one-week spike.
            </p>
            <p>
              Two things reset the clock. A new starter&rsquo;s first two games
              outweigh a veteran&rsquo;s quiet week in a blowout, because the role
              itself is new. And game script: blowouts inflate passing volume for the
              trailing team, so confirm a target spike came in competitive game script
              before treating it as a role change.
            </p>
            <p>
              Age still sits underneath every metric. A 24-year-old with rising snaps
              is a different bet from a 29-year-old with the same chart, because
              <a href="/guides/positional-aging-curves">positional aging curves</a> say
              the younger player can still grow into the role. Metrics describe the
              present. Dynasty value has to price the future.
            </p>
            <h2 class="static-section-title">Five mistakes to stop making</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Trading on one week.</strong> A single-game spike with no role
                  change behind it is noise. Wait for the second data point, or pay a
                  noise price, not a role price.</li>
              <li><strong>Buying efficiency without volume.</strong> Elite per-touch
                  numbers on five touches a game do not survive a larger sample. If the
                  role does not grow, the rate will fall.</li>
              <li><strong>Ignoring the depth chart.</strong> Metrics describe what a
                  player did in his old role. If he was just promoted, or just lost his
                  job to a returning starter, the old averages describe a situation
                  that no longer exists.</li>
              <li><strong>Comparing across roles.</strong> Slot receivers, deep
                  threats, pass-catching backs, and goal-line backs live in different
                  statistical neighborhoods. Compare a player to his own history and
                  his direct role peers.</li>
              <li><strong>Forgetting the offense.</strong> A 25% target share in a
                  pass-heavy attack beats the same share in a run-first offense.
                  Reattach player metrics to team context before you pay up.</li>
            </ul>
            <div class="highlight-box">
              Prioritize volume and role over efficiency. Opportunity is sticky,
              efficiency regresses, and the managers who trade on the first one beat
              the managers who chase the second.
            </div>
        """,
    },
    "rookie-draft-strategy": {
        "title": "Dynasty Rookie Draft Strategy",
        "summary": "How to value rookie picks, read prospect profiles, and avoid the most common "
                   "first-year-player mistakes in dynasty.",
        "published": "2026-06-15",
        "updated": "2026-10-02",
        "category": "Roster Construction",
        "body": """
            <p>
              The rookie draft is where dynasty championships are quietly built. Cheap,
              ascending young talent is the best value in the format: a rookie who hits
              gives you a starter on a cost-controlled roster spot for years. But rookie
              picks are also where managers most often overpay for hype, turning proven
              production into lottery tickets at exactly the wrong exchange rate.
            </p>
            <p>
              A good rookie draft is not about picking the best players. It is about
              knowing what each pick is worth, what actually predicts success, and
              when the right move is to trade the pick instead of making it.
            </p>
            <h2 class="static-section-title">Value the picks, then the players</h2>
            <p>
              Before you fall in love with a prospect, understand what the pick itself
              is worth. Early first-round rookie picks carry significant trade value
              because of their upside, but that value drops quickly into the second
              and third rounds. A late first is roughly a mid-tier veteran. Knowing
              the market price of a pick keeps you from trading a proven player for a
              lottery ticket.
            </p>
            <p>
              A useful habit: price the pick on your
              <a href="/dynasty-trade-value-chart">trade value chart</a> the way you
              would price a player. If a late first is worth roughly a mid-tier
              veteran, do not spend a league-winning starter to &ldquo;get
              younger&rdquo; unless the prospect&rsquo;s median outcome actually beats
              that veteran on your timeline.
            </p>
            <p>
              Future firsts deserve their own discipline. Next year&rsquo;s first is an
              option on a player who does not exist yet, and its value depends
              entirely on where it lands. Price it as a mid first unless you have real
              reason to think it will be early or late. Selling a future first to patch
              a one-week hole is how contenders quietly become average.
            </p>
            <h2 class="static-section-title">What actually predicts rookie success</h2>
            <p>
              Prospect evaluation is noisy, but four signals carry most of the weight:
            </p>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Draft capital</strong>: where the NFL drafted a player is one
                  of the best predictors of opportunity. Teams invest snaps and targets
                  in the players they spent premium picks on. A second-round receiver
                  with a path to snaps beats a fifth-round receiver with a highlight
                  reel.</li>
              <li><strong>Landing spot</strong>: the same prospect can be a
                  league-winner or a redraft afterthought depending on depth-chart
                  competition and offensive quality. A talented receiver buried behind
                  two entrenched veterans is a taxi-squad stash. Read the depth chart,
                  not the scouting report.</li>
              <li><strong>College production at a young age</strong>: players who
                  dominated early in their college careers (a strong &ldquo;breakout
                  age&rdquo;) hit at higher rates than older players who needed three
                  years to produce against the same competition.</li>
              <li><strong>Athletic profile</strong>: testing scores like RAS provide a
                  floor check, especially at receiver and running back. They do not
                  predict stardom, but players below certain athletic thresholds
                  almost never become every-down NFL contributors. Use athleticism to
                  eliminate, not to fall in love.</li>
            </ul>
            <p>
              You can study all of it on the
              <a href="/prospects">rookie prospects</a> page: college metrics, draft
              capital, athletic scores, and live ADP movement in one place.
            </p>
            <h2 class="static-section-title">Position priorities, by window</h2>
            <p>
              In most formats, prioritize wide receivers early. They have the longest
              dynasty shelf life and the highest hit rate near the top of rookie
              drafts. A receiver who hits in year one or two gives you five-plus
              seasons of production, which is exactly the asset a rookie pick is
              supposed to buy.
            </p>
            <p>
              Running backs offer immediate production but age out fast, so target
              them when you are contending. Rebuilders should stick with receivers
              early and add backs when the window opens.
            </p>
            <p>
              In Superflex, a rookie quarterback with a clear path to starting can be
              worth a top pick on its own. Format scarcity makes even an average young
              passer more valuable than a good young receiver. If your league-mates
              skip the second-round passer for a flashy receiver, that is usually your
              edge. See
              <a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a>.
            </p>
            <p>
              Tight ends are a patience position: most prospects take two years to
              become weekly starters. Fine in a rebuild, painful on a contender. If
              your league uses TE premium, the calculus changes; see
              <a href="/guides/te-premium-leagues">TE premium leagues</a>.
            </p>
            <h2 class="static-section-title">Draft by tiers, not by names</h2>
            <p>
              Organize your draft board into tiers, not a ranked list of names. Within
              a tier, players are roughly interchangeable; the edges come from taking
              the last player of a tier instead of the first player of the next one.
              If four receivers sit in your top tier and three are gone, take the
              fourth before you pivot to the top running back of the next tier.
              Reaching across a tier boundary for positional need is how you turn pick
              1.06 into pick 2.02 value.
            </p>
            <p>
              Tiers also tell you when to trade down. If your pick is the last
              selection of a tier and the next three picks all start the next tier,
              moving down a spot or two for a future third costs you nothing in
              expected value. Pay to move up only when it secures the last player of
              a tier, never to grab the first of the next one.
            </p>
            <p>
              Build the tiers before draft day from draft capital, landing spot, and
              your format&rsquo;s scoring. The managers who draft well are better at
              knowing where the cliffs are, not at ranking prospects 1 through 36.
            </p>
            <h2 class="static-section-title">When to trade the pick instead of making it</h2>
            <p>
              A rookie pick is currency, and the draft is not always the best place
              to spend it. The pick&rsquo;s value peaks in the weeks before your
              league&rsquo;s rookie draft, when every manager is dreaming on the same
              highlight reels. That is when you sell if you are not in love with the
              tier available at your slot.
            </p>
            <p>
              Rebuilders should usually keep early picks and trade late ones: the top
              of the draft is where the hit rate justifies the cost, while
              third-round picks are better packaged as sweeteners. Contenders should
              do the opposite: turn mid and late picks into proven production before
              the draft, when pick fever inflates their price.
            </p>
            <p>
              If someone offers a proven 24-year-old starter for your mid first, the
              answer is usually yes. Every pick you keep is a trade you did not make.
              Run the package through the <a href="/trade">trade calculator</a> first,
              then through the
              <a href="/guides/evaluating-a-trade">trade evaluation process</a>.
            </p>
            <h2 class="static-section-title">Common rookie-draft mistakes</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Drafting the jersey, not the role.</strong> Name recognition
                  from college broadcasts is not a projection. Check the depth chart,
                  the target competition, and the path to snaps before the brand.</li>
              <li><strong>Reaching for running backs in a rebuild.</strong> Draft
                  receivers early, add backs when the window opens.</li>
              <li><strong>Ignoring Superflex QB paths.</strong> A second-round passer
                  who can start in year two is often the best pick on the board and
                  the one your league-mates skip for a flashy receiver.</li>
              <li><strong>Trading future firsts in a panic.</strong> Next year&rsquo;s
                  first is an option on a player who does not exist yet. Selling it to
                  patch a one-week hole is how contenders quietly become average.</li>
              <li><strong>Falling in love with your picks.</strong> The draft is a
                  means, not an identity. If the market offers a proven young starter
                  for your pick, take the proven asset.</li>
              <li><strong>Drafting for need in round one.</strong> Take the best tier
                  available early; fill needs with trades and later picks.</li>
            </ul>
            <div class="highlight-box">
              Draft talent and opportunity, not name recognition. The best rookie picks
              are the ones your league mates aren&rsquo;t talking about yet.
            </div>
        """,
    },
    "buy-low-sell-high": {
        "title": "Buy-Low and Sell-High: Timing the Dynasty Market",
        "summary": "Dynasty value is always moving. Learn to recognize the windows where you can "
                   "buy a player below his real worth or sell above it.",
        "published": "2026-06-15",
        "updated": "2026-12-24",
        "category": "Market Movement",
        "body": """
            <p>
              Dynasty trade value is not static, it moves constantly with injuries,
              depth chart changes, hot streaks, and slumps. The managers who win their
              leagues over time are the ones who trade <em>against</em> these
              short-term swings: buying players the market has soured on and selling
              players it has temporarily overrated.
            </p>
            <p>
              Every week, a few players&rsquo; prices detach from their real outlook,
              in both directions. Your job is a process for telling real opportunities
              from traps before you send the offer.
            </p>
            <h2 class="static-section-title">Why the market swings: the overreaction cycle</h2>
            <p>
              Fantasy managers overweight what they just watched. A two-touchdown game
              feels like a breakout; a two-catch game feels like a collapse. Neither is
              usually true after one week, but leagues price both as if they were. This
              recency bias is structural: your league-mates set prices from memory, and
              memory is just the last few box scores.
            </p>
            <p>
              The cycle has a shape. A spike creates believers who bid the price up
              until production regresses and it drifts back. A slump works in reverse:
              panic sets in fast, the price bottoms quickly, and the patient buyer gets
              the discount. You make money by entering at the edges of other
              people&rsquo;s emotions.
            </p>
            <p>
              None of this works without a baseline for what a player is actually
              worth. Anchor every judgment to the
              <a href="/dynasty-trade-value-chart">dynasty trade value chart</a> and
              the <a href="/rankings/dynasty">current rankings</a> before you decide a
              price has moved. Cheap and expensive are meaningless without a reference
              point.
            </p>
            <h2 class="static-section-title">Buy low: the three windows that actually work</h2>
            <p>
              The buy-low that actually works is boring. You are not hunting a player
              who &ldquo;looked bad.&rdquo; You are hunting a player whose
              <em>role</em> is intact while his <em>results</em> are ugly.
            </p>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>The usage is intact, the points are not.</strong> Snaps,
                  target share, and red-zone looks are steady, but touchdowns and
                  yardage have dried up for two or three weeks. Points follow
                  opportunity far more often than opportunity follows points, which
                  makes this the highest-probability buy in fantasy. Confirm the role
                  with <a href="/guides/reading-advanced-metrics">opportunity
                  metrics</a> before you offer.</li>
              <li><strong>The talent is blocked, not broken.</strong> A young player
                  stuck behind an aging or injury-prone starter will eventually get
                  the job, and his price reflects the depth chart rather than his
                  ability. You are buying a future role at a backup&rsquo;s price, so
                  keep the cost proportional to the real risk that he stays
                  blocked.</li>
              <li><strong>The injury discount.</strong> A player coming off a minor
                  injury, where the panic is bigger than the long-term risk. Markets
                  treat all injuries as equal for about two weeks, so a three-game
                  soft-tissue absence gets nearly the same discount as a structural
                  problem. Know which one you are buying.</li>
            </ul>
            <p>
              In each case, the test is the same: would you still want the player if
              the slump lasted two more weeks? If yes, the price is the opportunity.
              If no, you are talking yourself into a bargain that is not one.
            </p>
            <h2 class="static-section-title">Sell high: the three windows that actually work</h2>
            <p>
              Selling high is socially harder than buying low: your league-mates just
              watched the player eat. You do not need the absolute top. You need to
              move a declining or lucky profile into a younger or stickier one before
              the market catches up.
            </p>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>The touchdown mirage.</strong> A player riding a touchdown
                  rate his opportunity cannot support. Five touchdowns on a 12% target
                  share is a loan from variance, and variance collects. Sell while the
                  box score is doing your marketing.</li>
              <li><strong>The aging veteran&rsquo;s last great month.</strong> An older
                  running back coming off a big stretch: sell the name before the
                  cliff. The market pays for recent production; the curve says the role
                  is living on borrowed time. A contender&rsquo;s fair rental price
                  beats what he will be worth to you in six months.</li>
              <li><strong>The fill-in spike.</strong> A backup who spiked in value
                  during a short injury fill-in for a starter who is about to return.
                  The role evaporates the moment the starter is back, and so does the
                  price. Move him the week before the return, not the week after.</li>
            </ul>
            <p>
              A good sell is one you still like a little; if you are desperate to dump
              the player, you waited too long.
            </p>
            <h2 class="static-section-title">Confirming with data instead of vibes</h2>
            <p>
              The clearest buy-low and sell-high signals show up as movement in value
              over time. The <a href="/top-movers">top movers</a> page tracks which
              players are rising and falling fastest, and
              <a href="/trade-intel">trade intelligence</a> surfaces market signals
              from real league activity. Pair those with the
              <a href="/rankings/dynasty">current rankings</a> to spot gaps between a
              player&rsquo;s price and his true outlook.
            </p>
            <p>
              Then verify the story underneath the movement. A falling price with intact
              usage is a buy signal; a falling price with collapsing snaps is just the
              market being right. A rising price on growing target share is a
              breakout; a rising price on touchdowns alone is a sell window. Make the
              movers list a weekly habit, same day every week: the managers who catch
              every window are not smarter, they just look regularly.
            </p>
            <h2 class="static-section-title">Timeline fit: the same dip, two different answers</h2>
            <p>
              Then check the deal against your timeline. A buy-low running back is a
              gift to a <a href="/guides/contending-in-dynasty">contender</a> and a
              trap to a <a href="/guides/dynasty-rebuild-strategy">rebuilder</a> who
              just added another 27-year-old. The same dip can be a win or a mistake
              depending on whether you need 2026 points or 2028 optionality.
            </p>
            <p>
              This is the step most managers skip. A 28-year-old receiver at a 20%
              discount is a great buy-low in the abstract and a terrible one for a
              team whose window opens in two years, because the discount expires before
              the window does. Always ask: will this player still be good when I am
              good? Rebuilders buy youth dips; contenders buy production dips.
              Different timelines, different shopping lists, same discipline.
            </p>
            <h2 class="static-section-title">Mistakes that turn patience into losses</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Forced contrarianism.</strong> Some players are simply good,
                  and the market is correctly expensive. If the metrics, the age curve,
                  and the depth chart all agree with the price, leave the player
                  alone.</li>
              <li><strong>Buying the dip on a lost role.</strong> A falling price with
                  falling snaps is not a discount, it is information. The buy-low
                  requires intact usage. Without it, you are catching a falling knife
                  and calling it value.</li>
              <li><strong>Bidding against yourself.</strong> Opening with your best
                  offer on a buy-low target tells the seller exactly how much you want
                  the player. Start fair but leave room; the whole point of a dip is
                  that you should not have to pay full price.</li>
              <li><strong>Selling a core piece for the thrill of it.</strong>
                  Sell-high applies to lucky profiles and aging rentals, not to
                  24-year-old target earners having a great month. Do not get so
                  addicted to selling spikes that you trade away the players spikes
                  are made of.</li>
              <li><strong>Confusing a buy-low with a lottery ticket.</strong> A young
                  player with no role and no production is not buying low, he is just
                  cheap. There has to be a reason the price recovers: talent, draft
                  capital, a path to snaps. Hope is not a catalyst.</li>
            </ul>
            <h2 class="static-section-title">The offseason is the buy-low season</h2>
            <p>
              Most of this guide is written for the season, when prices move weekly.
              The same logic runs slower and cheaper in the offseason, and it is
              worth a section of its own. From January through August there are no
              box scores to overreact to, so prices move on news, memory, and
              neglect. The receiver who finished the season hurt is priced on his
              last healthy month being ancient history. The running back whose team
              drafted competition is priced as if the competition already won the
              job. The veteran with no headlines is priced by whoever happens to be
              paying attention, which in July is almost nobody.
            </p>
            <p>
              That makes the offseason the best buy-low window of the year for a
              patient manager, with one discipline attached: the dip has to be about
              perception, not about a role that is actually gone. A player whose
              price fell because his situation got cloudy in March can be repriced
              by September. A player whose price fell because he lost his job is
              not a buy-low, he is just priced correctly. The
              <a href="/guides/dynasty-offseason-calendar">offseason calendar guide</a>
              maps which months produce which kind of dip, and the check is the same
              one this guide uses in season: buy the role, sell the spike, and let
              the market's memory do your discounting for you.
            </p>
            <div class="highlight-box">
              The market overreacts to recent results. Your edge is patience: buy the
              dip on talent, sell the spike on age and luck.
            </div>
        """,
    },
    "evaluating-a-trade": {
        "title": "How to Evaluate a Dynasty Trade",
        "summary": "A step-by-step process for judging any trade offer, beyond just adding "
                   "up the values on each side.",
        "published": "2026-06-15",
        "updated": "2026-10-02",
        "category": "Trade Case Studies",
        "body": """
            <p>
              Adding up trade values on each side of a deal is a useful first check, but
              it is only the beginning. The best trades aren&rsquo;t always the ones that
              &ldquo;win&rdquo; on raw value, they&rsquo;re the ones that make
              <em>your</em> roster better for <em>your</em> timeline. Here&rsquo;s a
              repeatable process.
            </p>
            <p>
              Run every significant deal through these steps in order. Each one catches
              a different kind of mistake, and skipping ahead is how fair-looking trades
              quietly lose leagues.
            </p>
            <h2 class="static-section-title">Step 1: Check the raw value</h2>
            <p>
              Start by comparing the total value on each side using format-appropriate
              numbers (1QB or Superflex). A quick way to do this is the
              <a href="/trade">trade calculator</a>, which grades both sides and
              suggests counters. If a deal is wildly lopsided on value, you usually
              have your answer.
            </p>
            <p>
              Use the same settings your league actually plays. Superflex vs 1QB is the
              big one (see <a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a>), but
              TE premium and roster size also move the result. A deal that looks fair on
              a generic chart can be a steal or a disaster once those knobs match your
              league.
            </p>
            <p>
              Sanity-check the calculator against the
              <a href="/dynasty-trade-value-chart">dynasty trade value chart</a> for any
              single player who dominates the deal. Calculators aggregate well but can
              blur one cornerstone piece. If one player is most of a side&rsquo;s
              value, price him individually first.
            </p>
            <h2 class="static-section-title">Step 2: Account for consolidation</h2>
            <p>
              Two good players are generally worth more than three mediocre ones,
              because starting lineup spots are limited and the best players are the
              hardest to replace. When you trade multiple pieces for one stud, expect,
              and accept, paying a small value premium for that consolidation.
            </p>
            <p>
              The reverse is true in a rebuild: unpacking a star into several younger
              pieces can be correct even if you &ldquo;lose&rdquo; a few points of
              value, because you cannot start the star enough times to justify holding
              him through a two-year trough. That is a timeline decision, not a
              calculator error.
            </p>
            <p>
              The test: after the trade, count how many weekly starters you have, not
              how many total points of value. If the deal adds a starter and costs you
              two bench players, you won the consolidation math regardless of what the
              grade says.
            </p>
            <h2 class="static-section-title">Step 3: Match the deal to your timeline</h2>
            <p>
              Are you contending or rebuilding? Contenders should trade youth and picks
              for proven, win-now production. Rebuilders should do the reverse: sell
              aging stars for young players and draft capital. A trade that&rsquo;s
              &ldquo;fair&rdquo; on value can still be wrong if it doesn&rsquo;t fit
              where your team is in its cycle.
            </p>
            <p>
              If you are unsure which mode you are in, count startable weeks and
              upcoming draft capital, not last year&rsquo;s record. A 5-9 team with
              three firsts is a rebuild even if the chat still thinks you are &ldquo;a
              quarterback away.&rdquo; Walk through
              <a href="/guides/dynasty-rebuild-strategy">rebuild strategy</a> or
              <a href="/guides/contending-in-dynasty">contending strategy</a> before
              you accept a deal that fights your window.
            </p>
            <p>
              Be honest about the middle. Most teams are neither pure contenders nor
              pure rebuilders, and the correct move is usually to pick a direction
              rather than straddle. A fair trade that keeps you in sixth place for
              three years is the most expensive kind.
            </p>
            <h2 class="static-section-title">Step 4: Value positional scarcity and need</h2>
            <p>
              A player is worth more to a roster that needs his position. Don&rsquo;t
              trade from a position of strength into another position of strength,
              address real lineup holes. In Superflex, weigh quarterback depth
              especially heavily: the gap between QB12 and QB24 is a season.
            </p>
            <p>
              Scarcity is league-specific. In a 14-team Superflex league, a starting
              quarterback is close to irreplaceable; in a 10-team 1QB league, you can
              stream the position. Price the player against your league&rsquo;s
              replacement level, not the national consensus. The
              <a href="/compare">compare tool</a> is useful here: line up your starter
              against the best available alternative and look at the actual gap.
            </p>
            <p>
              Need cuts both ways at the negotiating table. Never let the other
              manager know which position you are desperate to fill until the price is
              set. Desperation is a tax you pay voluntarily.
            </p>
            <h2 class="static-section-title">Step 5: Look past this week</h2>
            <p>
              Before you finalize, sanity-check the underlying trends from the
              <a href="/guides/reading-advanced-metrics">advanced metrics</a> and the
              <a href="/top-movers">top movers</a> page. You want to be buying
              ascending players and selling declining ones, not the reverse. A player
              with three straight weeks of growing target share is a different asset
              from one with the same season total built on a single outlier game.
            </p>
            <p>
              Check the age curve too. A 24-year-old WR2 coming off back-to-back
              top-20 finishes is appreciating; a 28-year-old RB with one year left of
              elite production is depreciating. The calculator prices the present well.
              Your job is to price the direction. See
              <a href="/guides/positional-aging-curves">positional aging curves</a>.
            </p>
            <p>
              Then sleep on any deal that moves a cornerstone. Dynasty trades are
              rarely so urgent that you must accept before the next snap. If the other
              manager is rushing you, that is information too.
            </p>
            <h2 class="static-section-title">Step 6: Negotiate the deal, not just the value</h2>
            <p>
              Most rejected trades fail on framing, not math. Lead with what the other
              manager gets, not what you want. &ldquo;This gives you two starters for
              your playoff push&rdquo; closes more deals than &ldquo;I need a running
              back.&rdquo; People accept trades they can defend in the group chat.
            </p>
            <p>
              Counter instead of rejecting. A first offer is an opening position, and a
              flat no ends a negotiation that a counter would have continued. If the
              calculator shows a gap, close it with the smallest piece that works: add
              a pick, swap a bench player, adjust a pick round. Small moves signal
              reasonableness and keep the conversation alive.
            </p>
            <p>
              Know your walk-away number before you start talking. Decide the least
              you would accept or the most you would pay, and do not move it because
              the chat got exciting. The managers who lose trades are usually the ones
              who negotiated against themselves.
            </p>
            <h2 class="static-section-title">Worked example: putting it all together</h2>
            <p>
              Say you are a contender, and you are offered a 27-year-old running back
              having a career year for your 23-year-old WR3 plus a second-round pick.
              Step 1: the calculator calls it close, maybe even slightly in your
              favor. Do not stop there.
            </p>
            <p>
              Step 2: you are consolidating two lesser assets into one starter, which
              favors the deal. Step 3: the timeline fits, since you need points now
              and the pick is a future asset you can spend. Step 4: check your running
              back room. If he becomes your RB1, the need is real; if he is your RB3,
              you are paying a starter&rsquo;s price for depth.
            </p>
            <p>
              Step 5 is where this deal usually gets done or dies. Is his production
              backed by a huge snap share, or by touchdowns? A 27-year-old back is a
              rental, so are you paying a rental price or a cornerstone price? If the
              usage is real and the price reflects one to two seasons of production,
              accept. If you are paying three seasons of value for one season of age,
              counter down or walk away.
            </p>
            <div class="highlight-box">
              A good trade makes your starting lineup better for your timeline. Value
              is the starting point; fit is the decision.
            </div>
        """,
    },
    "two-for-one-consolidation-trade-case": {
        "title": "Two Receivers for an Elite Running Back: Pricing a Consolidation Trade",
        "summary": "A worked consolidation case: Drake London, Tetairoa McMillan and a "
                   "throw-in quarterback for Bijan Robinson, priced live in 1QB and "
                   "Superflex, and what the gap in each format actually means.",
        "published": "2026-10-30",
        "updated": "2026-10-30",
        "category": "Trade Case Studies",
        "body": """
            <p>
              Every dynasty manager eventually faces the same shape of offer: two good
              players for one great one. The two-for-one consolidation trade is the most
              common deal in the format and the one managers grade worst, because the
              math feels simple (add up both sides) while the actual decision is not.
              This case study prices one real version of that offer with live values, in
              both major formats, and shows exactly where the raw math stops being the
              answer.
            </p>
            <div class="highlight-box">
              The finding: priced live on October 30, 2026, Drake London, Tetairoa
              McMillan and throw-in quarterback Justin Fields add up to Bijan Robinson
              in both formats: the package leads by 7 points in 1QB and sits 23 points
              short in Superflex, both inside the noise band. The quarterback who looks
              like nothing in 1QB is the piece that makes the Superflex side work.
            </div>
            <h2 class="static-section-title">The offer on the table</h2>
            <p>
              A manager deep at receiver offers <strong>Drake London and Tetairoa
              McMillan</strong> for <strong>Bijan Robinson</strong>, and throws in
              <strong>Justin Fields</strong>, a 27.6 year old bench quarterback, to
              close it. No picks change hands. Here is what each asset costs on the
              live chart, in 1QB value:
            </p>
            <table style="border-collapse:collapse;width:100%;font-size:15px;">
              <tr>
                <th style="text-align:left;padding:6px 8px;">Player</th>
                <th style="text-align:left;padding:6px 8px;">Position</th>
                <th style="text-align:left;padding:6px 8px;">Age</th>
                <th style="text-align:left;padding:6px 8px;">1QB value</th>
                <th style="text-align:left;padding:6px 8px;">Overall rank</th>
              </tr>
              <tr>
                <td style="padding:6px 8px;">Bijan Robinson</td>
                <td style="padding:6px 8px;">RB</td>
                <td style="padding:6px 8px;">24.7</td>
                <td style="padding:6px 8px;">1,101</td>
                <td style="padding:6px 8px;">2</td>
              </tr>
              <tr>
                <td style="padding:6px 8px;">Drake London</td>
                <td style="padding:6px 8px;">WR</td>
                <td style="padding:6px 8px;">25.2</td>
                <td style="padding:6px 8px;">604</td>
                <td style="padding:6px 8px;">17</td>
              </tr>
              <tr>
                <td style="padding:6px 8px;">Tetairoa McMillan</td>
                <td style="padding:6px 8px;">WR</td>
                <td style="padding:6px 8px;">23.5</td>
                <td style="padding:6px 8px;">494</td>
                <td style="padding:6px 8px;">22</td>
              </tr>
              <tr>
                <td style="padding:6px 8px;">Justin Fields</td>
                <td style="padding:6px 8px;">QB</td>
                <td style="padding:6px 8px;">27.6</td>
                <td style="padding:6px 8px;">10</td>
                <td style="padding:6px 8px;">QB40</td>
              </tr>
            </table>
            <p>
              London and McMillan sum to 1,098, and Fields adds 10, for a package of
              1,108. Robinson alone is 1,101. The package side leads by 7 points, which
              is 0.6% of the price of the player being bought. Fields carries no overall
              chart rank at a value of 10 in 1QB; QB40 is his rank on the quarterback
              board, and in this format he is priced like what he is here: a throw-in.
              For context at the top of the board, Jahmyr Gibbs leads at 1,143 and
              Robinson sits second, 42 points behind him, with Jaxon Smith-Njigba third
              at 1,037. A 7 point gap at this level is ordinary daily movement, not a
              meaningful edge.
            </p>
            <h2 class="static-section-title">What the raw math says, and what it cannot say</h2>
            <p>
              By the addition alone, this deal is dead even with a 7 point lean to the
              package, and that lean is where the beginner mistake starts: treating
              value as a verdict. Our
              <a href="/guides/evaluating-a-trade">trade evaluation guide</a> warns
              against exactly that. A value is a price, and prices have to be read
              against roster spots.
            </p>
            <p>
              The side receiving London and McMillan spends an extra starting spot to
              hold them, and a bench spot on Fields, to win the addition by only 7
              points. The side receiving Robinson gains the second most valuable player
              on the board and frees spots, which in practice become the best player on
              that manager's bench or a waiver spot that stays flexible. Starting spots
              are a real cost, and a 0.6% edge that needs extra spots to realize is not
              an edge at all: it is the consolidation premium, priced. Elite players
              cost more per point of value than merely good players, because there is
              exactly one spot in your lineup where a 1,101-value season fits and twenty
              ways to assemble 1,108 across two starting spots and a bench.
            </p>
            <p>
              Our standing rule applies here: a 42 and a 28 is a meaningful gap, a 42.1
              and a 41.8 is noise. Scaled to this chart, 7 points on a 1,101 base is the
              second kind. If your process cannot call this offer close to even in 1QB,
              the process is rounding harder than the market does.
            </p>
            <h2 class="static-section-title">The same trade in Superflex is a different trade</h2>
            <p>
              Now price the identical offer with Superflex values, the way a Superflex
              league must:
            </p>
            <table style="border-collapse:collapse;width:100%;font-size:15px;">
              <tr>
                <th style="text-align:left;padding:6px 8px;">Player</th>
                <th style="text-align:left;padding:6px 8px;">Superflex value</th>
              </tr>
              <tr>
                <td style="padding:6px 8px;">Bijan Robinson</td>
                <td style="padding:6px 8px;">1,011</td>
              </tr>
              <tr>
                <td style="padding:6px 8px;">Drake London</td>
                <td style="padding:6px 8px;">529</td>
              </tr>
              <tr>
                <td style="padding:6px 8px;">Tetairoa McMillan</td>
                <td style="padding:6px 8px;">438</td>
              </tr>
              <tr>
                <td style="padding:6px 8px;">Justin Fields</td>
                <td style="padding:6px 8px;">21</td>
              </tr>
            </table>
            <p>
              Start with the receivers alone: they sum to 967 against Robinson at
              1,011, a gap of 44 points, or 4.4%, which sits outside the noise band
              this chart teaches you to ignore. The two-for-one by itself is not a fair
              Superflex deal. Fields is what brings it back. He adds 21 of those 44
              points, more than double his 1QB price, and the full package lands at 988
              against 1,011: 23 points short, or 2.3%, back inside the band where fit
              decides. Priced on 1QB math, Fields looks like a nothing throw-in, 10
              points on an 1,101 price. In Superflex he is worth more than twice that,
              and he is the reason the same offer grades fair in both leagues.
              Superflex pricing pulls value toward quarterbacks and compresses the top
              of the running back and receiver market (Robinson's own price drops from
              1,101 to 1,011 between formats, while a top quarterback like Josh Allen
              rises from 599 to 1,038).
            </p>
            <p>
              This is the practical lesson behind our
              <a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a> guide: never grade
              a deal on the wrong format's numbers. A manager who screenshots the 1QB
              math into a Superflex league chat is arguing from a price list his league
              does not use. Here the two formats do not even agree on the sign of the
              margin: the package leads by 7 in 1QB and trails by 23 in Superflex, a 30
              point swing hiding inside one throw-in quarterback.
            </p>
            <h2 class="static-section-title">Age and position change the risk, not the price</h2>
            <p>
              The values already price in age, but the two sides carry different kinds of
              risk, and a good manager names it before accepting either side.
            </p>
            <p>
              Robinson is 24.7, a running back in his prime window, at the position with
              the earliest decline curve in the format. His price assumes several more
              elite seasons and no major injury; running back prices fall faster than
              any other position when either assumption breaks. London (25.2) and
              McMillan (23.5) are receivers, the position that holds value longest, and
              there are two of them: if one loses his quarterback or his target share,
              the other still starts for you. Fields (27.6) carries the third kind of
              risk: a bench quarterback is one injury or job change away from his price
              moving sharply in either direction, and the market prices him like it,
              which is exactly why he can be had as a throw-in. The package side is
              diversified. The Robinson side is concentrated in one of the two best
              assets on the board and the single most fragile aging curve.
            </p>
            <p>
              None of that overturns the price. It tells you who should be on which side.
              A contender with a thin running back room and receivers to spare takes
              Robinson and the freed spots, because his window is now and concentration
              is what contenders buy. A rebuilder, or a contender whose second running
              back spot is a weekly guess, takes the two receivers, the extra starter
              and the bench quarterback, because his problem is total lineup value
              across the next three seasons, not one ceiling slot.
            </p>
            <h2 class="static-section-title">How to run this check on your own offer</h2>
            <p>
              First, pull all four players on the
              <a href="/dynasty-trade-value-chart">dynasty trade value chart</a> with
              your league's format selected, and add each side yourself. Second, convert
              the gap to a percentage of the best player's value: under roughly 3%, treat
              the deal as even on price and decide it on fit, because daily recalculation
              moves prices by that much on ordinary news; above it, settle the price
              before you talk about fit. The two receivers alone were 4.4% light in
              Superflex here, and the throw-in exists because of that check. Third,
              count the roster spots each side consumes, and charge the side using more
              spots for it. Fourth, check direction before you decide the market is
              wrong: the <a href="/top-movers">top movers</a> page shows whether the
              players involved are rising or falling on role, and a receiver whose value
              is climbing on target share is a different asset from the same value built
              on touchdown luck. Our
              <a href="/guides/evaluating-a-trade">trade evaluation guide</a> walks the
              full process, and the <a href="/trade">trade calculator</a> runs this
              exact math on your league's settings when you are ready to send a counter.
            </p>
            <h2 class="static-section-title">The verdict on this one</h2>
            <p>
              Priced live, this offer is fair in both formats, and the formats still
              grade it differently. In 1QB the package leads by 7 points, 0.6%. In
              Superflex it trails by 23 points, 2.3%, and only gets that close because
              the throw-in quarterback is worth more than double there. Both gaps sit
              inside the noise band, so the value cannot make the decision for you and
              roster shape does. If you need the points in one spot, pay for the star
              and take the freed spots. If you need starters, keep the pair, the
              flexibility, and a bench quarterback whose price can only really move in
              one format. What you should not do is accept it, or reject it, in one
              format using the other format's spreadsheet: without Fields, the
              Superflex version of this deal is 4.4% light and is not fair at all.
            </p>
            <p>
              <em>Data and method: every value in this article was pulled on October 30,
              2026, from the BR Fantasy dynasty rankings, the dynasty quarterback
              rankings, and the dynasty trade value chart, and the pages were
              cross-checked against each other for every player named (1QB value,
              Superflex value, age, and rank). Fields sits outside the overall chart's
              top 150 in 1QB, so his rank shown is his quarterback board rank. Values
              recalculate daily, so read the tables as a dated snapshot of one real
              price structure, not a permanent price list.</em>
            </p>
            <div class="highlight-box">
              Bottom line: add the values, convert the gap to a percentage, charge for
              the extra roster spots, and re-price in your own format before you judge
              any two-for-one. A throw-in worth 10 in one format can be worth 21 in
              the other. Under a 3% gap in your format, you are not trading value, you
              are trading roster shape.
            </div>
        """,
    },
    "dynasty-rebuild-strategy": {
        "title": "How to Rebuild a Dynasty Roster",
        "summary": "When to tear it down, which assets to sell, and how to restock with youth "
                   "and picks without wasting two seasons.",
        "published": "2026-10-02",
        "updated": "2026-12-24",
        "category": "Roster Construction",
        "body": """
            <p>
              A rebuild is not a vibe. It is a decision that your current roster cannot
              reasonably win the league this season or next, so you will trade present
              production for future optionality. Done well, a rebuild lasts one
              offseason and one ugly year. Done poorly, it becomes a five-year hobby of
              collecting &ldquo;upside&rdquo; that never starts.
            </p>
            <h2 class="static-section-title">Admit the window is closed</h2>
            <p>
              Look at age, picks, and starting lineup quality together. If your
              skill-position core is 27-plus, you have no first-round picks in the next
              two drafts, and you are already out of the playoff picture by week
              eight, you are not &ldquo;a running back away.&rdquo; You are a seller.
              Staying in the middle, good enough to finish 7-7, is the most expensive
              place in dynasty. Mediocre teams draft late, lose trade leverage, and
              age out slowly.
            </p>
            <p>
              The first seller to the market gets the best prices; the fourth seller
              gets sympathy.
            </p>
            <h2 class="static-section-title">Sell the right aging pieces, and sell them early</h2>
            <p>
              Your best trade chips are productive veterans that contenders need this
              season: aging running backs, proven receivers still posting target
              share, and (in Superflex) a quarterback you cannot wait on. Price them
              with <a href="/guides/dynasty-trade-value">dynasty trade values</a>,
              then prefer packages that return young players with roles plus draft
              capital, not just a pile of thirds.
            </p>
            <p>
              Timing is half the trade. A 28-year-old running back is worth a
              first-round pick in October to a team chasing a title. The same player
              is worth a second in February after a lost season of wear. Sell
              production while it still looks like production. This is where the
              <a href="/guides/positional-aging-curves">positional aging curves</a>
              matter most: running backs depreciate fastest, receivers hold value
              longer, and quarterbacks barely depreciate at all. A rebuilding team
              should be selling the first category, holding the third, and being
              selective about the second.
            </p>
            <p>
              Do not sell young players with sticky usage just because you are
              rebuilding. A 23-year-old WR2 with 20% target share <em>is</em> the
              rebuild. Selling him for a future first feels active and is often a
              downgrade. The rule is simple: sell players whose best seasons are
              behind them, keep players whose best seasons are ahead, and be honest
              about which is which.
            </p>
            <h2 class="static-section-title">What you should be collecting</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Rookie firsts and early seconds</strong>, especially in years
                  with a known quarterback or receiver class. See
                  <a href="/guides/rookie-draft-strategy">rookie draft strategy</a>.
                  Future firsts from likely bad teams are the best currency in
                  dynasty; a first projected early can be worth double a first
                  projected late.</li>
              <li><strong>Young players whose opportunity is rising</strong> before the
                  points show up, the same profiles the
                  <a href="/breakouts">breakout engine</a> is built to flag. A
                  24-year-old receiver coming off back-to-back top-20 finishes with
                  growing target share is worth more than a rookie pick that has never
                  played a snap.</li>
              <li><strong>Quarterback youth in Superflex</strong>, even if they are
                  sitting this year. Rebuilds that ignore passers in Superflex restart
                  in three years. See
                  <a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a> for why the
                  format changes every valuation.</li>
              <li><strong>Tight end youth with a pulse</strong> in any format, and
                  especially in
                  <a href="/guides/te-premium-leagues">TE premium leagues</a>. The
                  position takes two to three years to develop, which is exactly the
                  length of your rebuild window.</li>
            </ul>
            <h2 class="static-section-title">The rebuild timeline: one ugly year, not five</h2>
            <p>
              A healthy rebuild has a shape. The first offseason is for selling: you
              move aging production for picks and young roles before values slide.
              The first season is for losing on purpose-adjacent terms: your lineup is
              young, your record is bad, and your draft position improves with every
              loss. The second offseason is for turning surplus into starters:
              packaging picks for a proven young player, not hoarding them forever.
            </p>
            <p>
              If you still cannot name a future starting lineup after two rookie
              drafts, you either sold the wrong players or you kept drafting running
              backs. A healthy rebuild produces a competitive roster as soon as the
              young core&rsquo;s usage arrives, not when every pick has
              &ldquo;hit.&rdquo; Switch from collecting to
              <a href="/guides/contending-in-dynasty">contending</a> the moment your
              starting lineup can actually win weeks. Holding picks past that point is
              how rebuilders miss their window on the way up.
            </p>
            <h2 class="static-section-title">How rebuilders should spend draft picks</h2>
            <p>
              Rookie picks are the most overvalued and most misused asset in dynasty.
              The miss rate on even first-round rookie picks is real, which means
              picks are often better spent as currency than as lottery tickets. That
              does not mean never draft. It means draft with a plan instead of
              drafting whoever falls.
            </p>
            <p>
              Early in a rebuild, lean toward drafting and stashing: your roster has
              room, your timeline is long, and a rookie who needs a year is fine. Late
              in a rebuild, when the core is nearly set, flip the surplus. Two
              mid-firsts for a proven 24-year-old starter is the classic window-opening
              move. Rebuilders who draft six rookies a year for three straight years
              end up cutting second-year players to make room for new darts. That is
              not asset accumulation. That is churn.
            </p>
            <h2 class="static-section-title">Trades you should not take just to &ldquo;get younger&rdquo;</h2>
            <p>
              Youth is not automatically good. A 22-year-old with 8% snap share and a
              crowded depth chart is not a building block; he is a dart. A 26-year-old
              receiver with 22% target share may be the best remaining core piece you
              have. Rebuilds fail when every productive veteran is sold for a pick
              that will be used on a running back two years from now.
            </p>
            <p>
              Use the <a href="/trade">trade calculator</a> to keep yourself honest,
              then apply the same
              <a href="/guides/evaluating-a-trade">fit checks</a> you would in any
              other deal. If the package does not leave you with startable youth or
              premium picks, you did not rebuild. You just got worse.
            </p>
            <h2 class="static-section-title">Common rebuild mistakes, answered directly</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>&ldquo;Should I tank for a better pick?&rdquo;</strong>
                  Deliberately setting bad lineups is against the spirit of most
                  leagues and often against the rules. You do not need to tank. A
                  young rebuilding roster loses naturally. Keep setting your best
                  lineup; the losses will come.</li>
              <li><strong>&ldquo;When do I stop selling?&rdquo;</strong> When your
                  remaining veterans are either part of the next window or worth more
                  to your lineup than the market will pay. Selling a productive
                  26-year-old for 60 cents on the dollar is worse than keeping
                  him.</li>
              <li><strong>&ldquo;What if nobody is buying?&rdquo;</strong> Then you
                  priced too high or you waited too long. Drop the ask, target the two
                  or three teams with real title odds, and remember that a good offer
                  in October beats a great offer that never comes.</li>
            </ul>
            <h2 class="static-section-title">The offseason is a rebuild's working season</h2>
            <p>
              A rebuild decided in October does most of its real work between
              January and the rookie draft. That is when the picks you collected
              get priced properly, when free agency opens roles on other rosters
              that make your stashed young players starters, and when contenders
              who fell short come shopping for the veterans you have left. Treat
              the offseason as the second half of the teardown, not the pause
              between seasons: map which of your young players gain or lose a path
              to snaps with every signing, and keep your remaining veterans on the
              market while playoff memories are still setting prices.
            </p>
            <p>
              It is also when a rebuild can stall. The failure mode is falling in
              love with the collection: a roster of picks and prospects that never
              gets converted into a core, because every individual asset feels too
              promising to trade. Set the conversion date when you start the
              teardown, usually the draft where your stockpiled picks land, and
              judge every offseason move by whether it brings that date closer.
              The <a href="/guides/dynasty-offseason-calendar">offseason calendar
              guide</a> lays out the windows in order. A rebuild with a calendar
              is a plan. A rebuild without one is just losing slowly.
            </p>
            <div class="highlight-box">
              Tear down once, sell aging production for youth and picks, and stop
              rebuilding the week your young core can win games.
            </div>
        """,
    },
    "contending-in-dynasty": {
        "title": "How to Contend in Dynasty Leagues",
        "summary": "How to recognize a real championship window and which trades actually "
                   "push a good team over the top.",
        "published": "2026-10-02",
        "updated": "2026-10-02",
        "category": "Roster Construction",
        "body": """
            <p>
              Contending is the opposite of collecting. You already have a starting
              lineup that can win a title this season, so every trade should be judged
              by whether it improves the weeks you will actually play, especially the
              playoff slate, not by whether it makes your roster &ldquo;younger&rdquo;
              on paper.
            </p>
            <h2 class="static-section-title">Confirm you are actually a contender</h2>
            <p>
              Record is a lagging indicator. Look at starting-lineup value, remaining
              schedule, and whether your core still has a year of production left. A
              6-3 team of 29-year-old running backs can be a contender this year and a
              rebuild in March. A 4-5 team with elite young skill players and a soft
              playoff schedule can still be a buyer.
            </p>
            <p>
              Run a simple audit. List your weekly starters and mark each one as
              &ldquo;bankable,&rdquo; &ldquo;fine,&rdquo; or &ldquo;hope.&rdquo; If
              more than two starters are hope, you are not a contender; you are a wish.
              Then check the playoff format: in a six-team bracket with byes, seeding
              matters enormously, and a team sitting third may need different moves
              than a team fighting for the last spot. Your record tells you where you
              are. Your starters tell you where you are going.
            </p>
            <p>
              Use the <a href="/rankings/dynasty">rankings</a> and your league&rsquo;s
              playoff-odds tools to sanity-check the chat. If you are a true bubble
              team, small buys (a RB2, a QB2 in Superflex) beat blockbuster sells of
              future firsts. The goal is to turn a coin-flip team into a favorite, not
              to turn a favorite into a coin flip.
            </p>
            <h2 class="static-section-title">Know your window&rsquo;s shape and expiry date</h2>
            <p>
              Not all contention windows look the same. A veteran window is built on
              aging production: backs and receivers in their late twenties who will
              fall off a cliff together, usually within one to two seasons. This
              window demands urgency. A young-core window is built on players 25 and
              under who are already producing; it can stay open for years and should
              be extended carefully rather than mortgaged. A one-year window appears
              when a rival&rsquo;s injury or a surprise breakout temporarily clears
              your path; it is real, but you should not pay three-year prices for it.
            </p>
            <p>
              The <a href="/guides/positional-aging-curves">positional aging curves</a>
              tell you which windows close fastest. Running-back-heavy contenders have
              the shortest fuse: when the cliff comes, it comes for the whole position
              group at once. Receiver- and quarterback-based contenders age more
              gracefully and can afford to be patient at the deadline. Name your window
              type before the trade deadline, because each type buys differently.
            </p>
            <h2 class="static-section-title">What contenders should buy</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Reliable weekly production</strong> at positions you actually
                  start. Volume running backs and high-floor receivers beat dart-throw
                  rookies in November. A 28-year-old back with one year of elite
                  production left is not a dynasty asset. He is a title asset, and
                  that is exactly what you are shopping for.</li>
              <li><strong>Injury insurance</strong> at your thinnest position. One
                  hamstring should not turn a title favorite into a streamer. Back up
                  the position where a single injury would cost you the most expected
                  points, not the position where you are already deep.</li>
              <li><strong>Quarterback depth in Superflex.</strong> Format scarcity
                  makes a startable QB2 more valuable in December than another young
                  WR4. See <a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a>. If
                  your second quarterback slot is a weekly question mark, that is your
                  biggest leak.</li>
              <li><strong>Playoff-schedule upgrades.</strong> A player with soft
                  matchups in your league&rsquo;s semifinal and final weeks is worth a
                  small premium over an equal player facing elite defenses. Marginal
                  edges decide close playoff games.</li>
            </ul>
            <h2 class="static-section-title">How to price a rental without wrecking the future</h2>
            <p>
              The right cost is usually a future first plus a depth piece, or a young
              player who is not in your starting lineup. Price it with the
              <a href="/trade">trade calculator</a> and the process in
              <a href="/guides/evaluating-a-trade">how to evaluate a trade</a>.
              Paying a premium is expected. Paying two future firsts for a rental who
              does not start for you is how contenders accidentally rebuild.
            </p>
            <p>
              The key distinction is whether the player starts for you. A rental who
              moves into your lineup every week can justify a first-round pick,
              because you are buying 8 to 10 starts that matter. A rental who sits
              behind your starters is a luxury, and luxuries should cost thirds, not
              firsts. Before you offer, write down the player&rsquo;s role on your
              team in one sentence. If the sentence includes the word
              &ldquo;depth,&rdquo; lower the bid.
            </p>
            <p>
              Also price the alternative: what does the same pick buy you in the
              offseason? A future first spent in October on a 29-year-old back is
              gone. A future first kept until February might buy a 24-year-old starter
              from a rebuilder. Only pay the October price when the title odds
              genuinely move.
            </p>
            <h2 class="static-section-title">In-season vs offseason buys</h2>
            <p>
              In-season, prioritize players with roles <em>now</em>. Offseason, you can
              still contend and improve the long-term core at the same time,
              especially at receiver and quarterback, where
              <a href="/guides/positional-aging-curves">aging curves</a> are slower.
              The offseason is also when rebuilders overpay for your aging backs. That
              is the <a href="/guides/buy-low-sell-high">sell-high</a> window you
              should use if a veteran just carried you through a title run.
            </p>
            <h2 class="static-section-title">Lineup weeks, not trophy case</h2>
            <p>
              Contending is about the weeks you will start a player, not about
              collecting every name that might be good in 2028. If a young receiver is
              your WR5, he is a trade chip for a back who will start in December. If
              your Superflex QB2 is a streamer, fix that before you add another
              prospect.
            </p>
            <p>
              Check remaining schedule and injury risk the same way you would in
              redraft. Dynasty value still matters so you do not torch the future for
              a two-week rental, but a title is worth a future late first. It is
              rarely worth two early firsts and your cheapest young starter.
            </p>
            <h2 class="static-section-title">Mistakes that end windows early</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Trading a cornerstone in his prime</strong> to &ldquo;get
                  picks back&rdquo; during a year you can win. Picks are for the
                  future. This year is the present.</li>
              <li><strong>Buying aging running backs in August</strong> when your
                  window is actually next season. August prices assume this-year
                  production; if you do not need it yet, wait for the in-season
                  discount.</li>
              <li><strong>Emptying the taxi squad</strong> of every interesting young
                  player for a committee back who will be irrelevant in 14 months,
                  unless that back is the difference in a title week.</li>
              <li><strong>Ignoring the second quarterback slot</strong> in Superflex
                  while adding a fourth receiver. Fix the scarcest position
                  first.</li>
            </ul>
            <div class="highlight-box">
              If the lineup can win the league, buy production that starts. Save the
              youth movement for the winter after a real window closes.
            </div>
        """,
    },
    "te-premium-leagues": {
        "title": "TE Premium Dynasty Strategy",
        "summary": "How extra tight-end scoring changes startup drafts, trades, and which "
                   "archetypes are actually worth paying up for.",
        "published": "2026-10-02",
        "updated": "2026-10-02",
        "category": "Roster Construction",
        "body": """
            <p>
              Tight-end premium (TEP) leagues award extra points per tight-end
              reception on top of whatever PPR the rest of the roster uses. The usual
              bump is +0.5 PPR for tight ends. That sounds small. Over a 17-game season it is
              not. It stretches the gap between the few tight ends who earn real
              volume and everyone else, and it changes how you should spend draft
              capital and trade chips.
            </p>
            <h2 class="static-section-title">Why the elite tier gets expensive</h2>
            <p>
              In standard PPR, a tight end competing with receivers for targets is
              often a positional afterthought. In TEP, those same targets are worth
              more than a receiver&rsquo;s. The handful of tight ends who see 20% or
              more of their team&rsquo;s targets become weekly difference-makers, not
              just &ldquo;TE1s.&rdquo; The market responds by pushing them up
              <a href="/rankings/dynasty">dynasty rankings</a> relative to a
              non-premium chart.
            </p>
            <p>
              That does not mean every tight end is a buy. The position is still
              bimodal: a small premium tier, a wide middle that is startable but not
              special, and a long tail of streaming options. Paying a first-round
              startup pick for a mid-tier tight end because &ldquo;it&rsquo;s
              TEP&rdquo; is how you strand capital. The premium rewards volume, not
              the position label. A tight end with 5 targets a game gets almost
              nothing from TEP; one with 8 targets a game gets a real boost. Pay for
              the targets, not the roster designation.
            </p>
            <h2 class="static-section-title">Startup draft effects</h2>
            <p>
              In a TEP startup, it is reasonable to take a true difference-making
              tight end earlier than you would in a 1-PPR league, especially if you
              are already set at quarterback in Superflex. A 24-year-old every-down
              tight end is a positional advantage that lasts for years, and TEP is the
              one scoring setting that makes the position worth an early pick.
            </p>
            <p>
              It is not reasonable to take the TE8 over a young receiver with a clear
              role. The middle of the position is still the middle: startable,
              replaceable, and available later. Use
              <a href="/guides/startup-draft-guide">startup draft strategy</a> and
              check values on the
              <a href="/dynasty-trade-value-chart">trade value chart</a> rather than
              following a generic &ldquo;TEP cheat sheet&rdquo; that ignores the rest
              of your build.
            </p>
            <p>
              The practical rule: pay the premium for the top tier, draft the middle
              tier at a discount, and stream the rest. The managers who win TEP
              startups are the ones who buy one difference-maker and let everyone
              else fight over TE9 through TE16.
            </p>
            <h2 class="static-section-title">Rookie drafts and development timelines</h2>
            <p>
              In rookie drafts, TEP raises the floor of early-declare tight ends with
              draft capital, but it does not erase development time. Most tight ends
              still take a year or two. A first-round NFL tight end is a better bet in
              TEP than in standard, but he is still a year-two asset, not a year-one
              starter.
            </p>
            <p>
              Rebuilders can wait; the timeline fits. Draft the young tight end, stash
              him, and let the premium compound. Contenders should prefer a proven
              volume tight end over a prospect unless the prospect is a clear premium
              talent. A contender spending a first-round rookie pick on a tight end
              who will not start this year is spending a win-now asset on a win-later
              player. See
              <a href="/guides/rookie-draft-strategy">rookie draft strategy</a>.
            </p>
            <h2 class="static-section-title">Trading in TEP</h2>
            <p>
              When you evaluate a deal, make sure both sides are scored as TEP. A
              tight end who looks &ldquo;expensive&rdquo; on a standard chart is often
              fairly priced once the premium is applied. The
              <a href="/trade">trade calculator</a> is the place to toggle that, then
              apply the same
              <a href="/guides/evaluating-a-trade">fit checks</a> you would for any
              other position: need, age, and whether you are contending.
            </p>
            <p>
              TEP creates a specific trade market: managers without a premium tight
              end will overpay at the deadline when the streaming options dry up. If
              you hold two, that is leverage. Shop the second one to the desperate
              team in October, not to the comfortable team in August. And when you are
              buying, buy in the offseason, when nobody is thinking about positional
              scarcity.
            </p>
            <p>
              Holding two premium tight ends is a real strategy in TEP because the
              waiver replacements are so much worse than at receiver. Holding four is
              usually a traffic jam. Trade the third for a need, do not wait for a
              perfect offer that never comes.
            </p>
            <h2 class="static-section-title">Roster construction: how many tight ends is enough</h2>
            <p>
              Two startable tight ends is the sweet spot in most TEP leagues: a weekly
              starter plus either a second premium option for flex or a young upside
              stash. Three is defensible if the third is a developing prospect with
              draft capital. Four is a roster clog that costs you depth at positions
              with more lineup spots.
            </p>
            <p>
              The waiver wire math explains why. In TEP, the gap between TE6 and TE18
              is enormous, while the gap between WR30 and WR50 is small. That means
              tight end depth has real trade value and receiver depth does not. Carry
              the extra tight end over the extra receiver when the choice is close,
              because the tight end is the one you can actually trade.
            </p>
            <p>
              In leagues with a dedicated tight end flex spot, add one more to the
              target. The extra starting slot doubles the value of depth at the
              position.
            </p>
            <h2 class="static-section-title">Mistakes that waste the premium</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Paying premium prices for non-premium volume.</strong> The
                  extra half point only matters if the catches exist. A blocking-first
                  tight end with 40 catches gains 20 points on the season. That is not
                  worth a first-round pick.</li>
              <li><strong>Drafting TE2s early in startups.</strong> The middle tier is
                  deep and cheap. Spend early capital on the difference-makers or on
                  other positions, then take your TE2 in the middle rounds.</li>
              <li><strong>Forgetting to toggle TEP in trade talks.</strong> Both sides
                  of every negotiation must use TEP values. A deal that looks fair on
                  standard scoring is a discount for the team receiving the tight
                  end.</li>
              <li><strong>Stashing four tight ends and no receivers.</strong> Depth has
                  to convert to lineup spots. Trade the surplus before it rots on
                  your bench.</li>
              <li><strong>Chasing last year&rsquo;s touchdowns.</strong> TEP rewards
                  targets, not scores. A tight end with 90 targets and 4 touchdowns is
                  a better TEP asset than one with 60 targets and 9 touchdowns, and
                  he is usually cheaper.</li>
            </ul>
            <div class="highlight-box">
              TEP makes true volume tight ends worth paying up for. It does not make
              every tight end a first-round asset.
            </div>
        """,
    },
    "startup-draft-guide": {
        "title": "Dynasty Startup Draft Strategy",
        "summary": "How to build a roster from scratch: where to spend early picks, when to "
                   "take quarterbacks, and how to avoid a pretty team that never wins.",
        "published": "2026-10-02",
        "updated": "2026-10-02",
        "category": "Roster Construction",
        "body": """
            <p>
              A dynasty startup is the one draft where the entire player pool is
              available at once. That makes it the highest-leverage event in the format
              and the easiest place to copy a flashy board instead of building a team.
              The goal is not to draft the most famous names. It is to leave with a
              starting lineup that has a timeline and enough depth to survive the first
              injury wave.
            </p>
            <h2 class="static-section-title">Pick a window before pick 1.01</h2>
            <p>
              Decide whether this startup is a win-now build, a balanced core, or a
              youth pile. You can adjust later, but the first four rounds should not
              fight each other. Mixing a 30-year-old bell-cow, two rookie receivers,
              and no quarterback plan in Superflex is how startups become immediate
              rebuilds.
            </p>
            <p>
              If you want to contend early, bias toward proven volume and accept that
              some of those players will need to be sold in two years. You are renting
              the present and you know it. If you want to grow, bias toward young
              receivers and (in Superflex) young passers, and be willing to be bad in
              year one. Both are valid.
              <a href="/guides/contending-in-dynasty">Contending</a> and
              <a href="/guides/dynasty-rebuild-strategy">rebuilding</a> are just those
              plans with the draft already over.
            </p>
            <p>
              The balanced core is the default for most managers and the hardest to
              execute: young enough to last, productive enough to win now. It requires
              discipline in the middle rounds, where the temptation is to draft names
              instead of roles. Whatever you choose, write it down before the draft
              starts. A plan you can check beats a feeling you cannot.
            </p>
            <h2 class="static-section-title">Format first, then position</h2>
            <p>
              In Superflex, elite and good-enough quarterbacks come off the board early
              for a reason. Falling behind at the position in round two is a hole you
              will spend three years filling. The math is simple: with up to 24
              passers starting league-wide, the replacement level is brutal. Draft your
              QB1 early, your QB2 before the run ends, and consider a third passer as
              insurance if the board allows.
            </p>
            <p>
              In 1QB, let someone else take the extra passer and spend the capital on
              skill-position talent. A second quarterback in 1QB is a handcuff, not a
              cornerstone, and every round you spend on one is a round you did not
              spend on a young receiver with a role.
            </p>
            <p>
              Tight-end premium similarly pulls true volume TEs up the board. Everyone
              else should still be ranked by the same
              <a href="/guides/dynasty-trade-value">trade-value</a> logic you will use
              after the draft: age, role, and replacement cost. Details are in
              <a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a>.
            </p>
            <h2 class="static-section-title">ADP is a clock, not a ranking</h2>
            <p>
              Startup ADP tells you when you will have to reach. It does not tell you
              who is better. If a player you want is going two rounds later than his
              value, wait. If the player you need never makes it back, that is the
              cost of nominating a plan. Compare ADP to the
              <a href="/dynasty-trade-value-chart">value chart</a> and to
              <a href="/guides/adp-vs-trade-value">ADP vs trade value</a> so you are
              not drafting a consensus board that already has no edge.
            </p>
            <p>
              One practical use: track which positions are flying off your specific
              board versus national ADP. Every draft room has its own biases. If your
              league overdrafts running backs, the value falls to receivers by round
              4. Adjust in real time instead of drafting the generic plan.
            </p>
            <p>
              The inefficiency you want is a player the room drafts in round 8 who
              your board prices as a round-5 value. That is not a reach. It is the
              whole game.
            </p>
            <h2 class="static-section-title">Rounds 5 through 12 decide the draft</h2>
            <p>
              Rounds 5 through 12 are where startups are decided. This is where
              managers either stack young receivers with roles or panic-draft a
              running back committee. The stars are interchangeable by round 5; the
              edges live in the middle.
            </p>
            <p>
              Prefer players with snaps and targets, even if they are less famous. A
              25-year-old WR3 with a locked-in 20% target share will outscore the
              bigger name who just lost his starting job, and he costs four rounds
              less. Use
              <a href="/guides/reading-advanced-metrics">advanced metrics</a> and
              <a href="/prospects">prospect profiles</a> instead of recency from last
              year&rsquo;s playoffs.
            </p>
            <p>
              Positional runs are the middle-round tax. When six tight ends go in
              eight picks, do not join the run at its peak unless the player is
              genuinely the last of a tier. Let the room overpay for the position and
              take the value that falls. Patience in the middle rounds is a
              competitive advantage because almost nobody has it.
            </p>
            <h2 class="static-section-title">The endgame: upside that does not need a lineup spot</h2>
            <p>
              Late, take upside that does not need a starting spot this year: rookies
              with draft capital, backup passers in Superflex, and injured players
              whose landing spot still makes sense. Your taxi squad and deep bench are
              the right home for darts.
            </p>
            <p>
              Do not take a 28-year-old free agent running back &ldquo;because he
              might get signed.&rdquo; That is redraft thinking, and it wastes the one
              part of the draft where dynasty managers are supposed to have an edge.
              Every endgame pick should answer one question: what does this player
              look like if the best realistic case happens? If the answer is a flex
              starter, pass. If the answer is a multi-year starter, take the swing.
            </p>
            <p>
              Handcuffs are endgame luxury, not strategy. One handcuff for your own
              early running back is fine. Three handcuffs for other people&rsquo;s
              backs is a bench full of lottery tickets that only pay if someone else
              gets hurt.
            </p>
            <h2 class="static-section-title">After the draft: the first 48 hours</h2>
            <p>
              The draft is not the end of team-building; it is the end of the
              beginning. The first two days after a startup are the most active
              trading window your league will ever have, because every roster has
              obvious surpluses and holes.
            </p>
            <p>
              Audit your roster honestly. Count your weekly starters by position and
              find the thinnest spot. Then shop your surplus before week 1: the fourth
              receiver you drafted is worth more to the manager who left the draft
              with two. Package depth into starters where you can, because
              consolidation wins championships. The
              <a href="/trade">trade calculator</a> is useful here, since startup
              values are still close to draft-day prices and both sides can see the
              math.
            </p>
            <p>
              Do not overreact to week 1. Every startup manager who drafts young will
              be tempted to blow it up after one bad Sunday. Your plan was built for a
              season, not a week. Make the trades that fix real holes, then let the
              roster play.
            </p>
            <div class="highlight-box">
              Choose a window, honor the format, and spend the middle rounds on roles,
              not names. The startup is a roster, not a celebrity list.
            </div>
        """,
    },
    "waiver-wire-and-faab": {
        "title": "Waiver Wire and FAAB Strategy for Fantasy Football",
        "summary": "How to spend a FAAB budget, when to use waiver priority, and which "
                   "pickups actually change a roster.",
        "published": "2026-10-02",
        "updated": "2026-10-02",
        "category": "Weekly Decisions",
        "body": """
            <p>
              The waiver wire is the only market in fantasy where you compete against
              the whole league every week without needing someone to say yes. In
              redraft it is how championships are patched together. In dynasty it is
              how you find the cheap young player who becomes next year&rsquo;s trade
              chip. The mechanics differ (priority list vs FAAB budget), but the
              evaluation does not: you are bidding on opportunity, not on last
              Thursday&rsquo;s box score.
            </p>
            <h2 class="static-section-title">FAAB vs waiver priority</h2>
            <p>
              FAAB (Free Agent Acquisition Budget) is a season-long pile of dollars you
              bid in secret. Hitting 100% of your budget in week three on a backup who
              lost the job by week six is a classic mistake. Hitting 0% until December
              and watching every useful add go to more aggressive managers is the
              opposite mistake. A simple split: save a real bid (often 15-40% depending
              on league size) for a genuine role change, and use small bids to win
              uncontested adds.
            </p>
            <p>
              Rolling priority rewards patience and punishes panic. If your league uses
              it, do not burn the top claim on a player you could have had for a
              mid-priority add. Save the claim for a starter-level role that will not
              last more than a week on waivers.
            </p>
            <h2 class="static-section-title">What is actually worth a claim</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li>A running back who just inherited a backfield because of injury,
                  with the snaps to match, not just a highlight carry. Snap share
                  above 50% on a real offense is the signal; a long touchdown run is
                  the noise.</li>
              <li>A receiver or tight end whose target share jumped after a
                  depth-chart change, which you can verify in
                  <a href="/guides/reading-advanced-metrics">advanced metrics</a>.
                  Two consecutive weeks above 20% target share is a role. One week at
                  25% is a data point.</li>
              <li>In Superflex, a quarterback who is suddenly starting. Format
                  scarcity makes streaming passers more valuable than in 1QB. Even a
                  mediocre starter has a floor that no waiver receiver can match.</li>
              <li>In dynasty, a young player who just earned a real NFL role even if
                  the short-term points are modest. That is future
                  <a href="/guides/dynasty-trade-value">trade value</a>. A 22-year-old
                  who just became a full-time starter is a better dynasty add than a
                  29-year-old who just had a two-touchdown game.</li>
            </ul>
            <p>
              What is rarely worth a big bid: a one-week dart throw with no path to
              snaps once the starter returns, a player you will not start or stash,
              and a name from a national recap that every other manager also saw. If
              the whole league is bidding, the price reflects the hype, not the role.
              Let someone else pay for the headline.
            </p>
            <h2 class="static-section-title">How to size a bid</h2>
            <p>
              Most managers bid from gut feel, which is why most FAAB mistakes are
              predictable. A workable framework: assign every target to one of three
              tiers. Tier one is a locked-in multi-week starter, the kind of add that
              changes your lineup. That is worth a real bid, often 25% or more of your
              remaining budget in shallow leagues. Tier two is a useful stash or
              streamer with a plausible path: 5 to 15%. Tier three is a lottery ticket
              or a one-week fill-in: the minimum, or nothing at all.
            </p>
            <p>
              Adjust for timing: a tier-one add in week three has more seasonal value
              than the same profile in week twelve, so early-season bids can run
              hotter.
            </p>
            <p>
              One more discipline: decide your drop before you bid. If you cannot name
              the player you are cutting, you do not actually have room, and you will
              end up cutting the new add two weeks later after paying for him. The
              <a href="/compare">compare tool</a> is useful here: stack the target
              against your worst bench player and make sure the add is actually an
              upgrade.
            </p>
            <h2 class="static-section-title">The Tuesday process: verify before you spend</h2>
            <p>
              The wire rewards managers who move on Tuesday with a plan, not managers
              who bid on every trending name. Build a short weekly routine. First,
              scan the <a href="/top-movers">top movers</a> and your league&rsquo;s
              trending adds to see who the market likes. Second, check the usage
              behind the name: snaps, routes, and target share on the
              <a href="/metrics">advanced metrics</a> page, plus the
              <a href="/breakouts">breakout board</a> for young players whose
              opportunity is trending up. Third, ask the role question: will this
              player&rsquo;s snaps still exist in a month? If the answer depends on a
              starter staying hurt with no timetable, discount the bid.
            </p>
            <h2 class="static-section-title">Dynasty-specific waiver habits</h2>
            <p>
              Taxi squads change the math. A rookie who is not startable this year can
              still be a correct add if he has draft capital and a path. Do not clog
              taxi with 28-year-old lottery tickets. Prefer the same traits you would
              want in a <a href="/guides/rookie-draft-strategy">rookie draft</a>: age,
              capital, and opportunity.
            </p>
            <p>
              In dynasty, every wire add should pass a second test: could this player
              be worth something in a trade by next season? A young player earning
              snaps has a rising
              <a href="/dynasty-trade-value-chart">trade value</a> even before the
              points arrive, which makes him currency. A veteran streamer has no
              future value at all. When the two are close for this week&rsquo;s
              lineup, the young player is usually the better dynasty add, because he
              appreciates while the veteran only depreciates.
            </p>
            <p>
              Also mind your roster&rsquo;s life cycle. A
              <a href="/guides/contending-in-dynasty">contender</a> should spend wire
              capital on production that helps now. A
              <a href="/guides/dynasty-rebuild-strategy">rebuilder</a> should spend it
              on youth with paths to roles, even if the payoff is a year away. The
              worst dynasty wire habit is a rebuilder burning FAAB on a 30-year-old
              streamer and a contender stashing a practice-squad rookie. Match the add
              to the mission.
            </p>
            <h2 class="static-section-title">Walkthrough: a real decision, step by step</h2>
            <p>
              Imagine it is Wednesday morning. A backup running back just rushed for
              110 yards after the starter left with an injury, and he is the
              most-added player in your league. Here is the process. First, check the
              snap share: he played 58% of snaps after the injury, not 25%. Good.
              Second, check the injury news: the starter is expected to miss four to
              six weeks. That is a real window, not a one-week rental. Third, check
              the schedule and the offense: a middling offense with a soft next month
              is fine; a bad offense means the volume may not convert. Fourth, set
              the tier: locked-in starter for a month, so tier one. Fifth, name your
              drop: your WR6, who has not cracked 40% of snaps all season. Sixth, bid
              with conviction but not panic: a strong bid, sized for your league,
              placed early in the week before the hype cycle peaks.
            </p>
            <h2 class="static-section-title">Mistakes that drain a FAAB budget</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Bidding on the headline, not the role.</strong> If the usage
                  did not change, the production will not repeat. Check snaps and
                  targets first, every time.</li>
              <li><strong>Saving everything for a rainy day.</strong> Unspent FAAB does
                  not score points. If a genuine role change appears in week five and
                  you are sitting on a full budget &ldquo;just in case,&rdquo; that
                  was the case.</li>
              <li><strong>Ignoring your drop.</strong> A great add attached to a
                  terrible drop is a sideways move. Know who you are cutting before
                  you bid.</li>
            </ul>
            <div class="highlight-box">
              Bid on roles that will still exist next month. Spend real FAAB rarely,
              and never spend it on a headline without usage behind it.
            </div>
        """,
    },
    "adp-vs-trade-value": {
        "title": "ADP vs Trade Value: Why Draft Price Is Not Trade Price",
        "summary": "Startup ADP and dynasty trade values answer different questions. "
                   "Here's how to use both without mixing them up.",
        "published": "2026-10-02",
        "updated": "2026-10-02",
        "category": "Market Movement",
        "body": """
            <p>
              Average Draft Position (ADP) is a record of where players have been taken
              in recent drafts. Dynasty trade value is an estimate of what those
              players are worth in trades right now. They are related, and they often
              disagree, and that disagreement is useful if you know which question you
              are answering.
            </p>
            <h2 class="static-section-title">Two numbers, two different questions</h2>
            <p>
              ADP answers one question: &ldquo;when will this player be gone?&rdquo;
              Trade value answers a different one: &ldquo;what is he worth right
              now?&rdquo; The first is a clock for draft day. The second is a price for
              every other day of the year.
            </p>
            <p>
              Mixing them up is expensive. Using trade value to decide when to draft a
              player means reaching two rounds early for a name the room would have
              let fall. Using ADP to judge a trade means pricing a deal with last
              month&rsquo;s news. Each number is excellent at its own job and mediocre
              at the other&rsquo;s.
            </p>
            <h2 class="static-section-title">What ADP is good for</h2>
            <p>
              ADP is a clock. In a startup, it tells you the latest you can reasonably
              wait on a player before someone else takes him. In a rookie draft, it
              tells you which names are likely gone at the turn. That timing function
              is ADP&rsquo;s superpower: nothing else tells you where your specific
              draft room draws its lines.
            </p>
            <p>
              ADP is also a measure of consensus hype, which is useful information
              even when you disagree with it. If the room is drafting a 30-year-old
              receiver two rounds above your board, let someone else pay the hype tax.
              And when you want to know whether your league will pay up for a certain
              quarterback, ADP tells you exactly how the crowd feels. Hype you can see
              is hype you can exploit, usually by fading it.
            </p>
            <h2 class="static-section-title">Where ADP misleads</h2>
            <p>
              ADP is a weak measure of true talent. Draft rooms are public, social,
              and slow to update after injuries and depth-chart news. A player can
              climb ADP for three weeks on a narrative while his snap share does not
              move. That is why BR Fantasy treats market data as one input into
              <a href="/guides/dynasty-trade-value">trade value</a>, not the whole
              model.
            </p>
            <p>
              ADP also lags role changes by design. It is an average of drafts that
              already happened, so it describes where the market <em>was</em>, not
              where it is going. A second-year receiver who earned a full-time role in
              week 3 will still show September ADP in October. The draft already
              happened. The trade market has moved on, and ADP cannot tell you by how
              much.
            </p>
            <h2 class="static-section-title">What trade value is good for</h2>
            <p>
              Trade value is for deals, keep-or-cut decisions, and comparing two
              players who will never share a draft room again. It can move daily with
              production and market trades. If you are asking &ldquo;should I accept
              this package?&rdquo; you want the
              <a href="/dynasty-trade-value-chart">value chart</a> and the
              <a href="/trade">trade calculator</a>, not last month&rsquo;s startup
              ADP.
            </p>
            <p>
              Trade value is a weak start/sit tool. A high dynasty number can belong
              to a young player you should bench this week, because the number prices
              his next four years and your lineup needs this Sunday. Do not start the
              expensive name over the boring volume earner because the chart said so.
            </p>
            <h2 class="static-section-title">When they diverge, look for a reason</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>ADP higher than trade value:</strong> the player is a
                  draft-room celebrity. Fine to let him go in a startup if your board
                  prefers a less-famous role player. Risky to buy him in-season at ADP
                  prices. This is the classic name-brand tax: the room remembers last
                  year&rsquo;s finish and has not priced in the new competition for
                  targets.</li>
              <li><strong>Trade value higher than ADP:</strong> the managers who
                  already own him will not sell cheap, even if drafters have not
                  caught up. That often happens after a mid-season breakout, when the
                  role changed after most drafts were held. See
                  <a href="/top-movers">top movers</a>. Chasing these players at the
                  new value is fine; expecting to buy them at ADP is how offers get
                  ignored.</li>
              <li><strong>Both falling:</strong> believe the role change until metrics
                  say otherwise. Do not &ldquo;buy the name&rdquo; just because ADP
                  used to be high. A falling ADP plus a falling trade value means the
                  market and the drafters agree something changed: usually snaps,
                  targets, or health.</li>
            </ul>
            <h2 class="static-section-title">Rookie ADP is its own animal</h2>
            <p>
              Rookie ADP is especially noisy before the NFL draft and again after
              training camp. Pre-draft boards rank prospects on college production and
              athletic testing. Post-draft, landing spot reshuffles everything: the
              same prospect can be a league-winner or an afterthought depending on
              depth-chart competition. Then camp reports move ADP again, often on
              beat-writer enthusiasm rather than depth-chart reality.
            </p>
            <p>
              Use <a href="/prospects">prospect profiles</a> and landing-spot context,
              not just a big board screenshot from May. And see
              <a href="/guides/rookie-draft-strategy">rookie draft strategy</a> for how
              to value the picks themselves once the noise settles.
            </p>
            <h2 class="static-section-title">Putting both to work</h2>
            <p>
              In a startup, draft with the ADP clock and pick with your board. ADP
              tells you that your target receiver usually lasts until round 6; your
              board tells you he is worth a round 4 pick. You wait until round 5 and
              take the discount. Trade value&rsquo;s job in a startup is quieter: it
              tells you which &ldquo;reaches&rdquo; are real reaches. If your board
              loves a player the value chart prices two rounds above ADP, that is not
              a reach, it is an inefficiency. Take it and let the room wonder.
            </p>
            <p>
              In-season, trade by value and forget ADP exists. By October, ADP is a
              photograph of a room that no longer exists. A mid-season breakout&rsquo;s
              ADP still says &ldquo;round 9 pick&rdquo; while his trade value says
              &ldquo;low-end WR2,&rdquo; and the manager who owns him knows which
              number matters. Check <a href="/top-movers">top movers</a> for where
              value is traveling, confirm the role on the
              <a href="/metrics">advanced metrics page</a>, and make your offer from
              the current price. The
              <a href="/guides/buy-low-sell-high">buy-low, sell-high</a> windows live
              exactly in these gaps between stale perception and current value.
            </p>
            <div class="highlight-box">
              Use ADP to time a draft pick. Use trade value to judge a deal. Mixing
              the two is how you overpay in March and under-sell in October.
            </div>
        """,
    },
    "positional-aging-curves": {
        "title": "Positional Aging Curves in Dynasty",
        "summary": "Why running backs fall off earlier than receivers and quarterbacks, "
                   "and how to stop treating every 27-year-old the same.",
        "published": "2026-10-02",
        "updated": "2026-12-24",
        "category": "Inside the Model",
        "body": """
            <p>
              Dynasty value is a bet on remaining seasons, not just remaining weeks.
              That is why two players with similar projections this year can sit in
              completely different tiers on a
              <a href="/dynasty-trade-value-chart">trade value chart</a>. Aging is not
              a cliff you notice on a birthday. It is a slow change in injury risk,
              role, and how NFL teams choose to use a player. The curve is different
              at every position.
            </p>
            <p>
              The practical consequence: stop pricing every 27-year-old the same. A
              27-year-old receiver with a locked-in target share is a core asset. A
              27-year-old running back with 1,500 career touches is a depreciating
              one. This guide gives you the shape of each position&rsquo;s curve and,
              more importantly, how to turn it into decisions.
            </p>
            <h2 class="static-section-title">Running backs: the steepest curve</h2>
            <p>
              Running backs take the most wear and have the shortest peak. Many still
              produce at 26 and 27; far fewer are weekly RB1s at 29. The decline rarely
              announces itself with one bad season. It shows up first as lost goal-line
              work, then as a committee role, then as a release. By the time the box
              score looks bad, the market has already moved.
            </p>
            <p>
              That does not mean you should never roster an aging back. It means their
              correct price is a rental: valuable to a
              <a href="/guides/contending-in-dynasty">contender</a>, dangerous as a
              cornerstone in a
              <a href="/guides/dynasty-rebuild-strategy">rebuild</a>. When an older
              back is having a career year, that is often the
              <a href="/guides/buy-low-sell-high">sell-high</a> window, not the time to
              extend your window around him. Check whether the production is coming
              from a huge snap share you cannot count on next year.
            </p>
            <p>
              Workload history matters as much as the birthday. A 26-year-old with
              three seasons of 300-touch work has more tread worn off than a
              26-year-old who spent two years in a committee. Age sets the
              neighborhood; career touches pick the house.
            </p>
            <h2 class="static-section-title">Receivers: a longer prime, with exceptions</h2>
            <p>
              Wide receivers as a group hold production deeper into their late 20s,
              especially high-volume players who do not rely on elite speed alone.
              Route-running and chemistry with the quarterback age better than pure
              speed, which is why possession receivers routinely outlast burners. A
              27-year-old WR1 with sticky target share is still a building block.
            </p>
            <p>
              But a 27-year-old gadget receiver who lives on big plays is not the same
              aging profile just because the birthdays match. Role determines the
              curve within the position: every-down target earners decay slowly, while
              situational deep threats fall off suddenly when one step goes. Price the
              role&rsquo;s aging curve, not the position&rsquo;s average.
            </p>
            <p>
              Young receivers can take a year to earn targets, so be careful in the
              other direction too. Paying up for a 22-year-old with draft capital and a
              clear path is usually better than paying up for a 24-year-old who has
              already failed to earn a role. Metrics help separate those cases; see
              <a href="/guides/reading-advanced-metrics">reading advanced metrics</a>.
            </p>
            <h2 class="static-section-title">Quarterbacks: format decides the price</h2>
            <p>
              Passers age more slowly than skill players, which is why veterans remain
              useful even as their dynasty number cools. A quarterback&rsquo;s value is
              tied to starting seasons, and starters routinely play into their
              mid-30s. In Superflex, a 32-year-old starter can still be a high-value
              asset because the replacement cost is so steep. In 1QB, that same player
              is often a cheap stabilizer. Details in
              <a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a>.
            </p>
            <p>
              Age still matters for the true elites you would build around for five
              years; it matters less for the QB12 you are starting this season. The
              common mistake is treating a 34-year-old QB2 like a depreciating asset
              to dump at any price in Superflex. Scarcity beats age at the position. A
              locked-in starting quarterback&rsquo;s floor has value that no
              24-year-old backup can replace.
            </p>
            <h2 class="static-section-title">Tight ends: late bloomers, then a cliff</h2>
            <p>
              Tight ends often break out later than receivers, so patience in year two
              and three is rational, especially in
              <a href="/guides/te-premium-leagues">TE premium</a>. Once they arrive,
              they can hold value into their late 20s, because the position rewards
              size, technique, and red-zone chemistry more than raw speed.
            </p>
            <p>
              The players to be careful with are 28-plus tight ends whose role is
              blocking-first with occasional scoring spikes. Those spikes are redraft
              candy and dynasty traps: a two-touchdown game does not change a 45%
              route share. Pay for every-down tight ends, not touchdown tourists.
            </p>
            <h2 class="static-section-title">Turning age into decisions: a checklist</h2>
            <p>
              BR Fantasy&rsquo;s values bake positional aging into the daily model so
              you do not have to apply a homemade discount in every trade. You still
              have to decide whether <em>your</em> window matches the player&rsquo;s
              remaining prime. Run every acquisition through these questions:
            </p>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>How many peak seasons are you buying?</strong> A 28-year-old
                  back gives a contender one or two. A 24-year-old WR2 gives a
                  rebuilder five. Price the seasons, not the name.</li>
              <li><strong>Does the role match the age?</strong> An every-down role
                  extends every curve. A situational role shortens it. A 29-year-old
                  every-down receiver is a safer hold than a 26-year-old gadget
                  player.</li>
              <li><strong>What does the workload history say?</strong> Heavy career
                  touches move running backs down their curve faster than birthdays
                  suggest. Check the odometer, not just the birth certificate.</li>
              <li><strong>Who replaces the production when it ends?</strong> If your
                  answer is a rookie pick that does not exist yet, you are rebuilding
                  around hope. Old players are fine as bridges; they are fatal as
                  foundations.</li>
              <li><strong>Is the market already pricing the decline?</strong>
                  Sometimes it is, and the veteran is fairly cheap. Age discounts are
                  only an edge when the market over-applies them.</li>
            </ul>
            <h2 class="static-section-title">When to break your own age rules</h2>
            <p>
              Rules are for the average case. Break them when the price already
              reflects the age: a 29-year-old WR1 with an intact target share selling
              at a 26-year-old&rsquo;s discount is a buy for anyone, because the
              market did your discounting for you. Break them for timeline fit: a
              contender buying a 28-year-old running back for a second-round pick is
              not violating the curve, he is renting exactly what the curve says the
              player still has.
            </p>
            <p>
              Break them in the other direction too. Youth is not a defense for a
              player who never earned a role. A 23-year-old receiver entering year
              three with a 12% target share is not young, he is a veteran of failing
              to get open. The curve describes players with roles. Without a role,
              there is nothing to age gracefully.
            </p>
            <h2 class="static-section-title">Using the curves in the offseason market</h2>
            <p>
              The curves do their most useful work in the offseason, because that is
              when birthdays quietly reprice rosters. A running back who turns 27
              in February loses value in March without playing a snap: the market
              prices the season he is about to have, and it prices one fewer prime
              season than it did in December. Receivers barely move on the same
              birthday, and Superflex quarterbacks can gain value over a winter
              simply by surviving it as a confirmed starter. Knowing which of your
              players the calendar is taxing, and which it is not, tells you who to
              shop before the tax shows up in the offers.
            </p>
            <p>
              The practical move is a winter audit. List your starters by position
              and age, mark the ones entering the steep part of their curve, and
              decide in January which ones you would sell at a fair price, because
              by the time the season starts their price will already include the
              year they just spent. The
              <a href="/guides/selling-aging-veterans">selling aging veterans guide</a>
              covers the timing of those sales. The curve does not tell you a player
              is finished. It tells you what the market will pay for his remaining
              seasons, and that number only moves in one direction.
            </p>
            <div class="highlight-box">
              Age is position-specific. Price running backs as rentals, receivers as
              cores, and Superflex quarterbacks as scarce seasons, not birthdays.
            </div>
        """,
    },
    "using-the-trade-calculator": {
        "title": "How to Use the BR Fantasy Trade Calculator",
        "summary": "A practical walkthrough of grading a deal, toggling league settings, "
                   "and turning a lopsided offer into a counter that might actually land.",
        "published": "2026-10-02",
        "updated": "2026-10-02",
        "category": "Guides",
        "body": """
            <p>
              The <a href="/trade">trade calculator</a> is the public tool most managers
              hit first: put players (and picks) on two sides, see how the values
              compare, and decide whether to accept, reject, or counter. It is not
              trying to replace your judgment. It is trying to stop you from
              negotiating from a screenshot of last year&rsquo;s rankings.
            </p>
            <h2 class="static-section-title">Step 1: match the calculator to your league</h2>
            <p>
              Before you add names, set the format. Superflex vs 1QB changes
              quarterback prices more than any other toggle. Team count and scoring
              (including TE premium) also move the result. If those settings are
              wrong, the grade is wrong, and you will either insult a league-mate with
              a lowball or accept a deal that only looks fair on a default chart.
              Background on why the numbers differ is in
              <a href="/guides/dynasty-trade-value">how dynasty trade value works</a>
              and <a href="/guides/superflex-vs-1qb">Superflex vs 1QB</a>.
            </p>
            <p>
              If you have already connected a league, the calculator can use your
              roster context. That is the difference between a generic &ldquo;side A
              wins by 8%&rdquo; and a deal that actually fills a hole you have.
              Connecting is optional for a quick public look; it is worth it if you
              trade often.
            </p>
            <h2 class="static-section-title">Step 2: build both sides completely</h2>
            <p>
              The most common calculator error is not the settings, it is an
              incomplete board. Include rookie picks on the side that is actually
              sending them. A &ldquo;player for player&rdquo; grade that forgets the
              extra second-round pick is how people think they won a trade that the
              rest of the league immediately calls a fleece.
            </p>
            <p>
              Add every piece, even the throw-ins. A third-round pick will not swing a
              grade much, but two thirds and a young bench stash add up, and leaving
              pieces off trains you to undervalue your own depth. If a deal has more
              than three players a side, grade the core pieces first, then add the
              depth to see whether it moves the needle.
            </p>
            <h2 class="static-section-title">Step 3: read the grade, then ignore it slightly</h2>
            <p>
              A balanced grade means the market thinks the packages are close, not
              that the trade is right for you. A lopsided grade means you should have
              a reason to continue: consolidation, a win-now running back, or a
              rebuild unpack. Those reasons are spelled out in
              <a href="/guides/evaluating-a-trade">how to evaluate a dynasty trade</a>.
              If you cannot name one, the grade is the answer. The calculator is the
              scale; that guide is the recipe.
            </p>
            <p>
              Treat small gaps as ties. A grade that says you are down 4% is not
              telling you to reject; it is telling you the packages are in the same
              band and the decision belongs to fit. When a single name is doing most
              of the work in a grade, look up that player&rsquo;s page for the
              long-form value context, then come back to the two-sided grade.
            </p>
            <h2 class="static-section-title">Step 4: turn a no into a counter</h2>
            <p>
              Counters exist because first offers are rarely final. Say the calculator
              shows you down about 12% on a deal you otherwise like: you send a
              30-valued receiver for a 26-valued running back plus a 20-valued young
              tight end. Add the smallest piece that closes the gap, a future third or
              a bench receiver with a pulse, instead of a message calling the other
              side crazy.
            </p>
            <p>
              The psychology matters as much as the math. Deals close when both
              managers can defend the result in the group chat. A counter that moves
              the grade from minus 12% to minus 3% while giving the other manager a
              story lands far more often than a technically perfect demand that makes
              them feel fleeced. If the gap is 30% or more, do not counter with spare
              parts: walk away or rebuild the package around a different centerpiece.
            </p>
            <h2 class="static-section-title">Step 5: picks break lazy grades</h2>
            <p>
              Rookie picks are the easiest pieces to misprice because they are options
              on players who do not exist yet. A future first is worth roughly a
              proven young starter in most formats, but its exact value depends on
              where it lands, which nobody knows. Price it as a mid first unless you
              have real reason to think it will be early or late.
            </p>
            <p>
              Never grade a &ldquo;player for player&rdquo; deal as close when a pick
              is attached and uncounted. And when you are the one receiving picks,
              check <a href="/guides/rookie-draft-strategy">rookie draft strategy</a>
              so you know what a first, second, and third actually buy. A first buys
              a real prospect. A third buys a lottery ticket. The calculator knows the
              difference; make sure you do too.
            </p>
            <h2 class="static-section-title">Step 6: when to override the grade</h2>
            <p>
              The calculator prices the market. You price your roster. Override a
              balanced grade when the deal clearly fits your window: a
              <a href="/guides/contending-in-dynasty">contender</a> should happily lose
              5% of raw value consolidating two flex pieces into one every-week
              starter, because starting spots are limited and the best players are
              hardest to replace. A
              <a href="/guides/dynasty-rebuild-strategy">rebuilder</a> should happily
              lose 5% unpacking an aging star into younger pieces.
            </p>
            <p>
              Also override for age curves the market has not fully priced. A
              28-year-old running back and a 24-year-old receiver can grade evenly
              while aging in opposite directions; see
              <a href="/guides/positional-aging-curves">positional aging curves</a>.
              The grade is a snapshot. Your job is to know which direction each asset
              is traveling.
            </p>
            <h2 class="static-section-title">Step 7: common calculator mistakes</h2>
            <ul style="margin-left:20px; line-height:1.8;">
              <li><strong>Wrong format toggle.</strong> Grading a Superflex deal on
                  1QB values under-prices every quarterback involved. Check the toggle
                  every time, not just the first time.</li>
              <li><strong>Chasing exact zero.</strong> A deal does not need to grade
                  at 0.0% to be good. Fit beats symmetry.</li>
              <li><strong>Ignoring direction.</strong> Check whether each name is
                  rising or falling on <a href="/top-movers">top movers</a> and
                  confirm usage with
                  <a href="/guides/reading-advanced-metrics">advanced metrics</a>
                  before you buy a dip that is actually a lost role.</li>
              <li><strong>Sending the cornerstone deal at midnight.</strong> Sleep on
                  any trade that moves a foundational player. Dynasty deals are rarely
                  so urgent that you must accept before the next snap, and if the other
                  manager is rushing you, that is information too.</li>
              <li><strong>Forgetting your league&rsquo;s norms.</strong> The
                  calculator cannot see that your league never trades first-round
                  picks in-season, or that one manager will not sell a certain player
                  at any price. Use the tool for the market half of the decision,
                  then be a human for the rest.</li>
            </ul>
            <div class="highlight-box">
              Set the format correctly, treat the grade as a first check, and only
              override it when the deal fits your window.
            </div>
        """,
    },
    "fantasy-playoff-checklist": {
        "title": "The Fantasy Playoff Checklist: Four Fixes Before Week 15",
        "summary": "The playoff version of roster management: set two defenses as a pair, "
                   "settle one kicker for Weeks 15 to 17, stash the right handcuffs, and "
                   "cut the decoration that is taking up bench space.",
        "published": "2026-12-10",
        "updated": "2026-12-10",
        "category": "Weekly Decisions",
        "body": """
            <p>
              The regular season rewards flexibility. The playoffs punish it. Across three
              weeks there is no time to recover from an empty lineup slot, a defense walking
              into a buzzsaw, or a kicker grabbed on Sunday morning because yours was on a
              bye. Managers who win Weeks 15 to 17 usually decided how those weeks would
              look before Week 15 started. This checklist is the four fixes to make now,
              and it is the playoff counterpart to our regular-season guide to
              <a href="/guides/streaming-defenses-and-kickers">streaming defenses and kickers</a>.
              The rules are different in December, and in one case they are the exact
              opposite.
            </p>
            <h2 class="static-section-title">Fix one: set two defenses, as a pair</h2>
            <p>
              In the regular season you roster one defense and stream it. In the playoffs
              you roster two, and you pick them as a pair. The question is not which defense
              is best in Week 15. The question is whether your two defenses, together,
              cover Weeks 15, 16 and 17 with no week where both are stuck in a bad spot.
              A second defense is insurance only when it covers a week your first defense
              is weak. Two defenses with the same soft week and the same hard week are not
              a pair. They are one defense taking up two bench spots.
            </p>
            <p>
              Work it week by week. Write down the opponent each defense faces in Weeks
              15, 16 and 17. Mark the week where your starter has the matchup you do not
              trust. The second defense exists for that week. If neither gives you a
              comfortable start in one of those weeks, the pair is not finished, and the
              wire is where you finish it. Do this in Week 14, not Week 16: the defense
              you want in Week 16 will be rostered by the manager who thought of it first.
            </p>
            <p>
              A worked example from our own playoff prep this season: New Orleans and
              Washington. Neither is a defense you brag about in August. Together they
              were the pair: their schedules interlocked across the three playoff weeks,
              and both were actually gettable, lightly rostered in most leagues while
              bigger names with worse playoff schedules were already owned. That is the
              shape to copy. Gettable beats famous. Coverage beats reputation.
            </p>
            <h2 class="static-section-title">Fix two: settle one kicker for all three weeks</h2>
            <p>
              Streaming kickers expires now. For the playoffs, pick one kicker on the sum
              of his Weeks 15 to 17 projection and stop. The three-week window is the
              whole point: a kicker with one great matchup and two bad ones is a worse
              playoff kicker than a steady one with three playable weeks, because there
              is no Week 18 in which to make the points back. You are not choosing the
              best kicker for Sunday. You are choosing the best kicker for the
              tournament.
            </p>
            <p>
              When we ran the three-week sums for this season's playoff window, the board
              looked like this: Matt Gay at 26.7 projected points across Weeks 15 to 17,
              Chase McLaughlin at 26.4, and Justin Tucker at 25.1. The names at the top of
              a three-week board are not always the names at the top of a one-week board,
              and several of them were available in most leagues when the board was built.
              The work is ten minutes: sum the three
              weeks, check the domes and the late-season weather spots, check that none
              of the three weeks is a bye or a backup-quarterback collapse waiting to
              happen, and make the add once.
            </p>
            <p>
              Then leave it alone. Every waiver move spent re-streaming a kicker is a move
              not spent on a defense pair or a handcuff, and every Sunday-morning swap is
              a chance to start the wrong one.
            </p>
            <h2 class="static-section-title">Fix three: stash the right handcuffs</h2>
            <p>
              A playoff bench is insurance with a three-week term, not a museum for players
              you liked in October. The highest-value insurance in fantasy football is the
              handcuff running back: the backup who becomes a league-winning starter the
              moment the man ahead of him misses time. In Week 15, an injury to a
              workhorse back makes his backup the most valuable free agent of the season,
              and he will not be free. He will be on the roster of the manager who
              stashed him in Week 14.
            </p>
            <p>
              Prioritize clearly. First, your own starters' backups, because that is the
              injury that actually ruins your lineup. Second, the backups to fragile or
              heavily worked starters on other rosters, the backs one snap away from
              twenty touches. What you are buying is not the backup's current production,
              which is usually nothing. You are buying the role he inherits, and roles
              are what score points in December. Our
              <a href="/guides/usage-over-box-score">usage over box score</a> guide makes
              the same argument from the other side.
            </p>
            <h2 class="static-section-title">Fix four: cut the decoration</h2>
            <p>
              The first three fixes need bench spots, and most benches are full. So the
              fourth fix funds the other three: cut the decoration. Decoration is any
              player you are rostering for comfort rather than for a week you can name.
              The usual suspects: a backup quarterback in a 1QB league. A second tight end
              parked behind an elite tight end you are never benching. A second kicker,
              always. A receiver you would never actually flex, held because dropping him
              feels like admitting the draft pick missed.
            </p>
            <p>
              The test for every bench spot is one question: name the playoff week and
              the circumstance in which this player starts for you. If you cannot name
              one, he is decoration, and the spot is worth more as a second defense or a
              handcuff. A bench full of players who need two injuries to matter is not
              depth. It is clutter with good names.
            </p>
            <h2 class="static-section-title">What would change this plan</h2>
            <p>
              Two things. First, a first-round bye: if you do not play Week 15, your
              window is two weeks, and the pair and the kicker should be chosen on Weeks
              16 and 17 alone. Second, an injury to one of your core starters changes
              the handcuff math overnight: the backup to your own remaining workhorse
              becomes the top stash, and a decoration cut you were postponing becomes
              urgent. Otherwise the checklist is finished: set the
              pair, settle the kicker, stash the handcuffs, cut the decoration. The
              <a href="/guides/waiver-wire-and-faab">waiver wire and FAAB guide</a> covers
              how to price the adds if your league charges for them.
            </p>
            <div class="highlight-box">
              Bottom line: in the playoffs you do not stream, you settle. Two defenses
              picked as a pair, one kicker picked for three weeks, handcuffs stashed
              before they are famous, and no bench spot spent on a player you cannot
              name a start for.
            </div>
        """,
    },

    "streaming-defenses-and-kickers": {
        "title": "Streaming Defenses and Kickers: The Regular-Season Playbook",
        "summary": "Draft them last, roster one of each, and stream the matchup every "
                   "week: defenses by the opponent's implied total, kickers by their "
                   "own team's, and never real FAAB on either.",
        "published": "2026-12-10",
        "updated": "2026-12-10",
        "category": "Weekly Decisions",
        "body": """
            <p>
              Defenses and kickers are the two positions where the gap between the best
              and the freely available is smallest, and where the weekly matchup moves
              the projection more than the name does. That makes them streamable, and
              streaming them well is a manufactured edge: no trades, no FAAB war, just
              a weekly decision made on the right signal. This is the regular-season
              playbook. When the playoffs arrive the rules flip, and our
              <a href="/guides/fantasy-playoff-checklist">playoff checklist</a> takes
              over: two defenses as a pair, one kicker settled for three weeks. Do not
              confuse the two games.
            </p>
            <h2 class="static-section-title">Draft them last, or do not draft them at all</h2>
            <p>
              Every pick you spend on a defense or a kicker before the final rounds is a
              pick you did not spend on a running back or receiver who might become a
              starter. The math is not close. A defense drafted in the ninth round does
              not outscore a defense streamed competently by anything like the value of
              the bench player you passed on. The last two rounds of the draft exist
              for these positions. If your league
              lets you skip one and pick him up before Week 1, even better: one more
              bench spot spent on a player with upside.
            </p>
            <p>
              The same logic caps what they are worth all season. A defense or kicker
              carries almost no trade value, should never be the reason a trade is made,
              and should be the first name off your roster when a bench spot is needed
              for a skill player with a real path. Treat both as weekly rentals and
              every later decision gets simpler.
            </p>
            <h2 class="static-section-title">Roster one of each</h2>
            <p>
              In the regular season, a second defense or a second kicker is a bench spot
              paying rent to nobody. A bye week tempts managers into holding two, and
              the correct answer is almost always to drop the one on bye and stream his
              replacement. The exception
              proves the rule in December only: the playoff checklist rosters two
              defenses on purpose, as a pair, for a three-week window. Outside December,
              one of each is the whole strategy, and the freed spots belong to
              handcuffs and stashes.
            </p>
            <h2 class="static-section-title">Stream the defense by the opponent, not the defense</h2>
            <p>
              The single most useful number for a streaming defense is the opponent's
              implied team total: the points the market expects the other team to score.
              Low opponent total, good defense start. A defense scores by stopping
              scoring, so you want the offense least likely to score. Chasing the
              defense that scored twenty last week is
              chasing sacks and turnovers, the two least predictable events in the box
              score, usually against an offense that will not cooperate twice.
            </p>
            <p>
              Work a week ahead when you can: the best streaming defense for next week
              is cheapest this week, before his matchup is the headline. Check the
              opponent's quarterback situation before the logo: a backup quarterback
              behind a healthy line is a better target than a star behind a hurt one.
              What you are avoiding matters as much as what you are chasing: never
              stream into an offense with a high implied total just because the defense
              is a name brand.
            </p>
            <h2 class="static-section-title">Stream the kicker by his own team, the dome, and the wind</h2>
            <p>
              Kickers are the mirror image. A kicker scores when his own team moves the
              ball and stalls, so you want a high implied total for his team, an offense
              good enough to reach field goal range and mortal enough to settle there.
              Dome kickers remove the weather variable entirely. Outdoors, wind is the
              factor that actually matters for kickers, more than cold or a famous leg:
              strong wind moves field goal attempts and shortens the range a coach will
              trust. Our
              <a href="/guides/usage-over-box-score">usage over box score</a> guide makes
              the general version of this point: weather counts where it hits the
              position, and for kickers it hits hardest of all.
            </p>
            <p>
              Last week's points are not the signal for either position. A kicker's
              fifteen-point week is three long attempts his offense happened to give
              him, not a new talent level, and a defense's twenty is two takeaways that
              will not schedule a return visit. Adding last week's top scorer on
              Tuesday means the matchup check got skipped. The position resets every
              week. Let it.
            </p>
            <h2 class="static-section-title">Spend nothing to do it</h2>
            <p>
              Streamers should cost zero FAAB and never a high waiver claim. The whole
              edge of streaming is that the supply is endless: most defenses and kickers
              are unrostered, and the gap between your first choice and your fourth is
              a point or two in a bad week.
              Burning FAAB or a priority claim to win a streamer is paying starter
              prices for a rental. Put in a zero-dollar bid, take whoever clears, and
              keep your budget for the running back whose role just changed, the add
              that actually swings a season. The
              <a href="/guides/waiver-wire-and-faab">waiver wire and FAAB guide</a>
              covers how to size those real bids.
            </p>
            <h2 class="static-section-title">What would change this</h2>
            <p>
              Almost nothing inside the regular season, which is the point: the playbook
              is a habit, not a take. A defense dominant enough to be matchup-proof for
              a month can be held through a soft stretch, and a kicker in a dome on the
              league's best offense can sit in the slot for weeks. Those are holds, not
              drafts or trades, and when their schedules turn they go back in the pool.
              And when Week 15 arrives, close this playbook and open the playoff
              checklist. Streaming is how you get to the tournament. Settling is how
              you win it.
            </p>
            <div class="highlight-box">
              Bottom line: draft defense and kicker last, roster one of each, stream the
              defense against the lowest opponent total and the kicker behind the
              highest team total in a dome when you can, and spend zero FAAB doing it.
              Last week's points are weather, not climate.
            </div>
        """,
    },

    "panic-meter-when-to-worry": {
        "title": "Panic Meter: When to Actually Worry About a Player",
        "summary": "One bad week is weather. The Panic Meter scores concern on trend, "
                   "role, and context: what earns a high score, what caps it, and why "
                   "the evidence is always the last three weeks, not the last game.",
        "published": "2026-12-10",
        "updated": "2026-12-10",
        "category": "Weekly Decisions",
        "body": """
            <p>
              Every Monday, fantasy football produces a fresh list of disasters: the
              first-round pick who scored four points, the breakout who vanished, the
              quarterback who threw for 170 yards against a defense everyone else
              torched. The instinct is to treat each one as news. Most of them are
              weather. The Panic Meter exists to separate the two, with a stubborn rule
              set: a score from 0 to 10, high bands that are hard to reach, evidence
              that is always a trend, and a hard cap on what one bad game can do. This
              guide is the method behind the weekly board, with a full worked edition in
              <a href="/guides/panic-meter-week-9">Panic Meter: Week 9</a>.
            </p>
            <h2 class="static-section-title">The bands, and what they mean</h2>
            <p>
              The scale runs in five bands. Relax, 1 to 2, is a player whose role never
              moved and whose bad week was finishing variance. Monitor, 3 to 4, is a
              real trend forming inside an intact job: worth watching, worth a hedge on
              the bench, not worth a move. Worry, 5 to 6, is where the evidence starts
              costing you points on purpose: the role or the offense around the player
              has genuinely worsened, and starting him is now a decision rather than a
              default. Panic, 7 to 8, means the job itself is going or gone: a split
              that has confirmed, a replacement who has taken the work, a timeline that
              stretches for weeks. Full Panic, 9 to 10, is reserved for the season
              breaking: the role, the offense, and the timeline all pointing the wrong
              way at once. A meter where everything is a nine is not a meter.
            </p>
            <h2 class="static-section-title">The persistence gate: three weeks or a structural change</h2>
            <p>
              A player cannot reach the Panic band on one game. To score a 7 or higher,
              he needs either a negative trend across three or more weeks, or a
              structural change: a role loss that has held for two-plus weeks, a
              benching, or an injury with a real timeline attached. One bad week caps
              the score no matter how ugly the box score looks, because one bad week is
              what variance is. Running backs get stuffed by great run defenses,
              receivers lose games to wind, tight ends vanish in blowouts their team
              wins. None of that is a trend, and a meter that panics at it teaches
              managers to sell low on schedule.
            </p>
            <p>
              The gate cuts the other way too. When a trend does clear three weeks, the
              meter does not grade on a curve. A lead back whose carries have halved
              three weeks running, in games his team was trying to win, has a structural
              problem whether or not any single week was catastrophic. The score is
              built from the direction and duration of the slide, and from whether the
              cause is still standing. The evidence lines under every score cite the
              trend, never just the latest game.
            </p>
            <h2 class="static-section-title">Audit the circumstances before the player</h2>
            <p>
              Before any score is set, the week gets audited for circumstances. Weather:
              a wind game suppresses passing and kicking, and a receiver's two-target
              day in forty-mile-an-hour wind is a weather report, not a role report.
              Game script: a back on a team down three scores did not lose his job, he
              lost his game state, and the carries return in a normal week. Volume: if
              the targets and touches held and only the finishing failed, the process
              was fine and the score stays low. Circumstances first, because they
              explain most bad weeks completely. The player second, for the weeks they
              do not. Our
              <a href="/guides/usage-over-box-score">usage over box score</a> guide goes
              deeper on the same habit.
            </p>
            <h2 class="static-section-title">The top-five protection rule</h2>
            <p>
              A player producing at a top-five level at his position cannot land in the
              Panic band on a slide alone. Elite producers have the longest leashes in
              the sport because their roles are the most secure and their bad weeks are
              the most likely to be pure variance. If a top-five player's role
              genuinely breaks, that is structural, and the gate lets the score rise on
              the structure, not the points. The burden of proof is reversed for the
              best players in the league: the meter assumes the role survives until
              the usage says otherwise, over multiple weeks.
            </p>
            <h2 class="static-section-title">How to use a score once you have one</h2>
            <p>
              A Panic Meter score is not a start or sit instruction, and not a trade
              instruction. It is a triage. Relax means start him and stop thinking
              about it, and if another manager is panicking, it can mean buy. Monitor
              means hold, watch the next two weeks of usage, and make sure your bench
              has an answer if the trend confirms. Worry means the start is a real
              weekly decision now: check the matchup, the context, and your alternative
              before you lock him in out of habit. Panic means act: bench him for a
              live alternative, or sell him to the manager who is still reading last
              month's rankings, before the role finishes going. The worst use of the
              meter is the most common one: seeing a 6 and dropping the player outright.
              A score tells you how hard to look. It does not look for you.
            </p>
            <h2 class="static-section-title">What would change a score</h2>
            <p>
              Usage, in either direction, faster than points. A Worry-band back whose
              carries and snaps snap back for two weeks comes down the board even if
              the points lag, because the job is the asset. A Monitor-band receiver
              whose target share cracks for a third straight week goes up even if he
              salvaged one of those weeks with a touchdown, because the touchdown is
              hiding the trend the meter is built to catch. Injury news changes scores
              only when it carries a timeline; a questionable tag is a Sunday-morning
              check, not a panic input. A coaching or quarterback change is structural
              the moment it is announced, because it rewrites every role downstream.
              The meter moves when the job moves. Everything else is scoring noise.
            </p>
            <div class="highlight-box">
              Bottom line: panic is a conclusion, and it has to be earned. Three weeks
              of trend or a structural change, circumstances audited first, elite
              players innocent until the usage proves otherwise. One bad week is
              weather, and you do not sell your roster over weather.
            </div>
        """,
    },

    "usage-over-box-score": {
        "title": "Usage Over Box Score: Why Snaps and Targets Predict Points",
        "summary": "Yards can be luck. Snaps are a job. How to read usage, role, and "
                   "form to make start and sit calls before the points show up, and "
                   "where weather and injuries actually fit.",
        "published": "2026-12-10",
        "updated": "2026-12-10",
        "category": "Weekly Decisions",
        "body": """
            <p>
              The box score is the loudest liar in fantasy football. It will tell you a
              receiver is a star because he turned three targets into 110 yards and a
              touchdown, and that his teammate is finished because nine targets became
              forty quiet yards. A month later the first player is unstartable and the
              second is a top-twenty receiver, and the box score acts surprised. Snaps,
              targets, and carries are a coaching staff telling you, in public, who
              their players are. This guide is how we read them.
            </p>
            <h2 class="static-section-title">Snaps are a job, yards are an outcome</h2>
            <p>
              A snap share is an employment record. When a running back plays seventy
              percent of his team's snaps, the staff is saying he is the offense's
              answer at the position: first down, passing downs, and usually the goal
              line too. When that share slides to forty over three weeks, the answer
              changed, whether or not anyone announced it. Yards per carry swing
              wildly on blocking, game script, and one broken tackle. A back can
              average 2.9 yards a carry behind a collapsing line and be exactly as
              talented as he was in September. Manage by yards and you bench good
              players in bad situations and chase bad players in good ones. Manage by
              the job. The job is what repeats.
            </p>
            <p>
              Targets work the same way for receivers and tight ends. A target is a
              quarterback and a play caller choosing a player, on purpose. Target
              share, the slice of the team's throws a player
              earns, is the cleanest measure of that trust. A receiver on nine targets
              a game with bad efficiency is a buy, because efficiency regresses and
              trust compounds. A receiver scoring on two targets a game is a sell,
              because touchdowns on no volume are a loan, and the loan comes due.
            </p>
            <h2 class="static-section-title">The three drivers of a start or sit call</h2>
            <p>
              Every start and sit decision we make runs on three inputs, in this order.
              Form: what the player has actually produced recently, read over three or
              four weeks, never one. Role: what his usage says his job is now, which is
              related to form but not the same thing, since a player can hold a huge
              role through a quiet month. Matchup: what the opponent does to his
              position, which adjusts the call at the margins. The order matters
              because managers instinctively run it backwards, starting with the
              matchup logo and ending with the player. Matchup is the weakest of the
              three signals. Role is the strongest. When form and role agree, the call
              is easy. When they fight, when the points are bad and the role is great,
              or the points are great and the role is shrinking, believe the role and
              treat the fight itself as the information.
            </p>
            <h2 class="static-section-title">Usage reprices a player before the points do</h2>
            <p>
              The most valuable pattern in fantasy football is a role that has already
              changed and a box score that has not caught up. A receiver whose targets
              have climbed for three straight weeks while his yardage lags is about to
              have the week everyone calls a breakout, and the time to acquire or start
              him is before it. The mirror
              image is just as tradable: a starter whose snaps are quietly bleeding to
              a teammate while the points hold up on touchdowns is a sell at full
              price, weeks before the collapse. Our values and our
              <a href="/guides/buy-low-sell-high">buy-low and sell-high</a> process move
              on sustained usage changes and shrug at single scoring spikes. A
              three-game spike in yards is less informative than a three-game spike in
              snaps and targets. Yards can be luck. Snaps are a job.
            </p>
            <h2 class="static-section-title">Read the trend like a skeptic</h2>
            <p>
              Usage can lie too, if you read it carelessly. A backup's snap spike in a
              blowout is garbage time, not a promotion. A receiver's target surge in a
              game his team trailed by thirty is a script artifact. A starter's quiet
              usage week in a game his team won by running out the clock is a game
              state, not a demotion. The checks are quick: was the game competitive,
              was the role there in the first half as well as the fourth quarter, and
              did the usage survive the following week against a normal opponent. One
              week of usage is a hint. Two is a signal. Three is a fact you should be
              managing by. That is the same persistence standard the Panic Meter uses.
            </p>
            <h2 class="static-section-title">Injuries and weather: the two checks before kickoff</h2>
            <p>
              Two things change on Sunday morning, and both override the above. First,
              injury status: check it fresh, every time. A questionable
              tag changes the lean or, at minimum, attaches a check-the-inactives
              condition to it, and a player returning from a multi-week absence often
              returns to a managed role. A start
              or sit call made on Thursday's usage data and never re-checked against
              Sunday's inactives is half a call. Second, weather: it only counts where
              it actually hits the position. Wind is the big one, and it hits kickers
              and deep passing hardest, because it moves field goal range and
              downfield accuracy. Rain and cold move far less than the pregame
              graphics suggest, and dome games remove the question entirely.
              Do not bench a target-earner over a forecast. Do check a kicker or a
              deep-ball receiver in real wind.
            </p>
            <h2 class="static-section-title">What would change the read</h2>
            <p>
              A role is a fact until the staff revises it, and the revisions announce
              themselves in the same data: a teammate's return from injury that
              re-splits a backfield, a quarterback change that re-aims the target tree,
              a trade that imports a starter into a room. When any of those land, throw
              out the trend lines built under the old structure and start counting
              again. What never changes the read is a single box score. The managers
              who win these arguments are not the ones with the best opinions about
              players. They are the ones who keep reading the employment records
              while everyone else reads the highlights.
            </p>
            <div class="highlight-box">
              Bottom line: manage by the job, not the outcome. Snaps and targets over
              three weeks tell you what a player is; one week of yards tells you what
              happened. Check injuries and inactives before kickoff, respect wind
              where it actually bites, and let usage reprice your players before the
              box score does it for everyone.
            </div>
        """,
    },

    "panic-meter-week-9": {
        "title": "Panic Meter: Week 9",
        "summary": "The Week 9 board, first published November 9, 2026: two role flips "
                   "confirm at the top, a Detroit cluster boards together, and the "
                   "league's most secure role anchors the Relax end.",
        "published": "2026-11-09",
        "updated": "2026-11-09",
        "category": "Weekly Decisions",
        "body": """
            <p>
              This is the Week 9 edition of the Panic Meter, first published on
              November 9, 2026, covering the Week 9 Thursday and Sunday games. The
              method is the one in our
              <a href="/guides/panic-meter-when-to-worry">Panic Meter guide</a>: a score
              needs a trend of three or more weeks or a structural change, circumstances
              are audited before the player, and the evidence under every score cites
              the trend, not just the latest game. Week 9 produced the board's clearest
              top of the season: two running back rooms that flipped in Week 7 and
              confirmed the flip in Week 9, the pattern the persistence gate is built
              to catch.
            </p>
            <img class="guide-photo" src="/static/images/guides/panic-jeanty.jpg" alt="Ashton Jeanty in a Raiders uniform during a game">
            <h2 class="static-section-title">The Week 9 board</h2>
            <div class="guide-board">
              <div class="pm-row pm-panic">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Ashton Jeanty</span> <span class="pm-pos">RB, LV</span></div>
                  <div class="pm-score"><div class="pm-num">8</div><div class="pm-band">Panic</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">6 carries, split even with Washington. The lead role is gone.</p>
              </div>
              <div class="pm-row pm-panic">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">J.K. Dobbins</span> <span class="pm-pos">RB, DEN</span></div>
                  <div class="pm-score"><div class="pm-num">8</div><div class="pm-band">Panic</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">4 carries to Coleman's 17. The flip stuck for a second week.</p>
              </div>
              <div class="pm-row pm-panic">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Tucker Kraft</span> <span class="pm-pos">TE, GB</span></div>
                  <div class="pm-score"><div class="pm-num">7</div><div class="pm-band">Panic</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">3 targets in a 45-point game. Golden and Watson took 18.</p>
              </div>
              <div class="pm-row pm-worry">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">D'Andre Swift</span> <span class="pm-pos">RB, CHI</span></div>
                  <div class="pm-score"><div class="pm-num">6</div><div class="pm-band">Worry</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">3.1 points after 27.9 last week. No catches on one target.</p>
              </div>
              <div class="pm-row pm-worry">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Zay Flowers</span> <span class="pm-pos">WR, BAL</span></div>
                  <div class="pm-score"><div class="pm-num">6</div><div class="pm-band">Worry</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">3 catches for 6 yards. Lamar is on IR, Brissett takes over.</p>
              </div>
              <div class="pm-row pm-worry">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Jared Goff</span> <span class="pm-pos">QB, DET</span></div>
                  <div class="pm-score"><div class="pm-num">6</div><div class="pm-band">Worry</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">170 yards, no touchdowns, against a soft Miami defense.</p>
              </div>
              <div class="pm-row pm-worry">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Derrick Henry</span> <span class="pm-pos">RB, BAL</span></div>
                  <div class="pm-score"><div class="pm-num">5</div><div class="pm-band">Worry</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">17 carries for 57 yards. His third dud in four weeks.</p>
              </div>
              <div class="pm-row pm-worry">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Jameson Williams</span> <span class="pm-pos">WR, DET</span></div>
                  <div class="pm-score"><div class="pm-num">5</div><div class="pm-band">Worry</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">2 targets while St. Brown took 10. His share is 8 percent.</p>
              </div>
              <div class="pm-row pm-worry">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Sam LaPorta</span> <span class="pm-pos">TE, DET</span></div>
                  <div class="pm-score"><div class="pm-num">5</div><div class="pm-band">Worry</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">Under 7.5 points three straight weeks. Targets capped at 5.</p>
              </div>
              <div class="pm-row pm-worry">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Quinshon Judkins</span> <span class="pm-pos">RB, CLE</span></div>
                  <div class="pm-score"><div class="pm-num">5</div><div class="pm-band">Worry</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">15 carries for 43 yards against the softest run defense in the league.</p>
              </div>
              <div class="pm-row pm-monitor">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Kyren Williams</span> <span class="pm-pos">RB, LAR</span></div>
                  <div class="pm-score"><div class="pm-num">4</div><div class="pm-band">Monitor</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">9.1 points. Corum took 11 carries again. The split is settling.</p>
              </div>
              <div class="pm-row pm-relax">
                <div class="pm-head">
                  <div class="pm-id"><span class="pm-name">Jaxon Smith-Njigba</span> <span class="pm-pos">WR, SEA</span></div>
                  <div class="pm-score"><div class="pm-num">2</div><div class="pm-band">Relax</div></div>
                </div>
                <div class="pm-meter" aria-hidden="true"><span class="pm-seg on"></span><span class="pm-seg on"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span><span class="pm-seg"></span></div>
                <p class="pm-line">10 targets in a 17-point game. The role is untouched.</p>
              </div>
            </div>
            <p>
              Two names were kept off the board on purpose, and the reasons are part of
              the method. Jaylen Waddle was excluded on the injury rule after a
              concussion exit in the first half: a player who leaves a game hurt does
              not get a panic framing for the game he left. Lamar Jackson is on injured
              reserve with a thumb injury and a reported six-to-nine-week timeline, so
              his context is carried on the cards of the Baltimore players he leaves
              behind rather than as a score of his own.
            </p>
            <h2 class="static-section-title">Ashton Jeanty, 8: the split confirmed</h2>
            <p>
              Jeanty carried 6 times for 25 yards at San Francisco, caught 5 of 7 targets
              for minus 5 yards, and scored 7.0 PPR points in a 38 to 17 loss. The other
              half of the sentence is Mike Washington Jr., who also took 6 carries: Las
              Vegas ran 15 times total, and the rookie who was drafted as a workhorse
              got the same rushing workload as his backup. This was his second straight
              week on the meter after scoring a 9 in Week 8, and the carry trend is the
              whole case: 23, 21, 19, 15, 10, 10, 8, 2, 6 across the season. The
              two-carry game was not a blip. It was the new split announcing itself.
              There was no matchup rescue either: San Francisco had allowed 23.4 points
              per game to running backs through Week 8, a mid-soft spot, and his
              expected fantasy points for the week still sat at 13.4. The looks that
              remained went for 20 total yards. When the carries, the efficiency, and
              the context all point the same way for a month, the gate calls it what it
              is: Panic.
            </p>
            <h2 class="static-section-title">J.K. Dobbins, 8: the room flipped and stayed flipped</h2>
            <p>
              Dobbins took 4 carries for 18 yards and one catch for 4 yards, 3.2 points,
              at Carolina. Jonah Coleman took 17 carries plus 4 targets, scored 18.8,
              and carried in every quarter. Like Jeanty, Dobbins was a holdover, a 6 in
              Week 8, and like Jeanty the trend line is the argument: his carries over
              his last five games ran 18, 17, 6, 7, 4. The room flipped in Week 7 and
              Week 9 was the confirmation, in a game Denver won 26 to 21 while running
              27 times, which removes the game-script defense entirely. The matchup
              offered no excuse either: Carolina had allowed 26.0 points per game to
              running backs through Week 8, the third-softest run spot in the league.
              His expected points collapsed from a 9.4 per-game rate through Week 8 to
              4.3 in Week 9. The opportunity itself left, and a running back without
              opportunity is a bench player with a famous name.
            </p>
            <img class="guide-photo" src="/static/images/guides/panic-kraft.jpg" alt="Tucker Kraft in a Packers uniform during a game">
            <h2 class="static-section-title">Tucker Kraft, 7: invisible in a 45-point game</h2>
            <p>
              Kraft's line is the strangest on the board: 3 targets, 1 catch for 1 yard,
              1.9 points, in a game Green Bay won 45 to 27 with Jordan Love throwing for
              372 yards and 3 touchdowns. The Packers put 27 targets into that game and
              18 of them went to Matthew Golden (10 targets, 32.4 points) and Christian
              Watson (8 targets, 30.1). Kraft had been the steadiest target at the
              position: 6, 3, 8, 7, 5, 8, 6, 6 targets over the first eight weeks at
              11.1 points per game. New England's defense, which had allowed 11.9 points
              per game to tight ends, offers some context, but a TE1's share does not
              halve in a 45-point game on matchup alone. His expected points fell to 6.4
              against a 10.8 per-game rate through Week 8. A tight end's value is his
              share of a passing offense, and for one week, in the offense's best game
              of the year, the share went somewhere else. That is a Panic-band week with
              a clear path down: one normal target week restores the order.
            </p>
            <h2 class="static-section-title">The Worry band: Swift, Flowers, and Goff</h2>
            <p>
              D'Andre Swift (6) scored 3.1 points a week after 27 carries and 27.9:
              12 carries for 31 yards, one target, no catches, in a 27 to 24 win over
              Tampa Bay. What held the score at a 6 instead of the Panic band is that
              the role did not flip: he still led Chicago's room with 12 of 22 team rush
              attempts and carried in all four quarters. Tampa Bay had allowed 16.9
              points per game to backs, the third-toughest run spot in the league. The
              opportunity halved and the finishing vanished, but the job is his, and the
              meter prices jobs.
            </p>
            <img class="guide-photo" src="/static/images/guides/panic-flowers.jpg" alt="Zay Flowers in a Ravens uniform during a game">
            <p>
              Zay Flowers (6) caught 3 of 6 targets for 6 yards on Thursday night in a
              33 to 10 loss to Jacksonville. His share held at 38 percent of Baltimore's
              16 team targets, so the role is intact. The offense around it is not.
              Lamar Jackson is on injured reserve for a reported six to nine weeks,
              Tyler Huntley is out for the year, rookie Joe Fagnano started Thursday
              (18 attempts, 60 yards, 2 interceptions), and Jacoby Brissett, acquired by
              trade, was expected to start the rest of the way. It was Flowers' second
              straight week on the meter, Baltimore's fourth straight loss, and the
              panic here is honestly a quarterback panic with a wide receiver's name on
              it. Jacksonville had allowed 37.1 points per game to receivers, a soft
              spot that never got a chance to matter.
            </p>
            <p>
              Jared Goff (6) threw 25 times for 170 yards, no touchdowns and an
              interception, 6.3 points, in a 19 to 9 loss at Miami: the worst week of
              the season for a quarterback running at 20.4 points per game through Week
              8. His Week 8 dud had an excuse, the league's toughest quarterback defense
              in Minnesota. Miami, which had allowed 20.6 points per game to
              quarterbacks, the eighth-softest spot, offered none. He dragged the whole
              offense with him: Detroit scored 19, Jameson Williams saw 2 targets, and
              Sam LaPorta stayed under 7.5 points for a third straight week. Three of
              his weapons are on this board with him, which is the tell that this is an
              offense-level event, not three separate player problems.
            </p>
            <img class="guide-photo" src="/static/images/guides/panic-henry.jpg" alt="Derrick Henry in a Ravens uniform during a game">
            <h2 class="static-section-title">The 5s: Henry, Jameson Williams, LaPorta, and Judkins</h2>
            <p>
              Derrick Henry (5) carried 17 times for 57 yards with no targets, 5.6
              points, on Thursday night, while Justice Hill turned 9 carries and 3
              targets into 18.2. The four-week shape is the case: 21.0, 5.0, 5.9, 14.0
              and now 5.6, three games under 6 in four weeks for a back drafted as an
              RB1 who had averaged 17.1 per game through Week 8. Context held the score
              at a 5: Jacksonville was the toughest run spot in the league at 16.3
              points per game allowed, and Baltimore played the night with a rookie
              undrafted quarterback, so boxes were loaded. The forward worry is real
              even so: with Jackson out six to nine weeks, the stacked boxes are the
              rest-of-season picture, not a one-night one.
            </p>
            <img class="guide-photo" src="/static/images/guides/panic-jameson.jpg" alt="Jameson Williams in a Lions uniform during a game">
            <p>
              Jameson Williams (5) saw 2 targets, 8 percent of Detroit's 25, while
              Amon-Ra St. Brown took 10, a week after Williams' own lines of 9 targets
              (26.1 points) and 6 targets (17.0). Boom-bust is his baseline, which caps
              the score: a two-target game is inside his distribution. Sam LaPorta (5)
              made it three straight weeks under 7.5 points (2.8, 6.5, 7.2) with target
              lines of 2, 5 and 5 against the 8, 7, 13 and 5 of his first four full
              games, and he did it against Miami, the third-softest tight end spot in
              the league at 19.2 points per game allowed. The soft spot produced 7.2.
            </p>
            <img class="guide-photo" src="/static/images/guides/panic-judkins.jpg" alt="Quinshon Judkins in a Browns uniform during a game">
            <p>
              Quinshon Judkins (5) carried 15 times for 43 yards, 5.5 points, at New
              Orleans, the softest run spot in the league at 29.9 points per game
              allowed to backs through Week 8, and the spot produced 2.9 yards per
              carry. His share cracked with it: 15 of Cleveland's 34 rush attempts
              (44 percent) after 11 of 15 (73 percent) in Week 8, while Dylan Sampson
              took 8 carries plus 6 targets and outscored him. His Week 8 dud had a
              role excuse. This one has neither, and his expected points of 12.1 against
              5.5 actual say the opportunity was flex-level and the return was a bench
              line.
            </p>
            <img class="guide-photo" src="/static/images/guides/panic-kyren.jpg" alt="Kyren Williams in a Rams uniform during a game">
            <h2 class="static-section-title">Kyren Williams, 4: a split that is settling, slowly</h2>
            <p>
              Kyren Williams scored 9.1 points at Washington on 15 carries for 45 yards
              while Blake Corum took 11 carries for 58 and outscored him at 11.8. The
              split is three weeks old, not one: Corum's carries run 17, 11, 11 over
              Weeks 7 to 9 after 5, 5 and 9 over Weeks 3 to 6, and Kyren's share of the
              Rams' 29 rush attempts was 52 percent, a committee number for a back
              drafted as a bellcow. What holds this at a 4, Monitor rather than Worry,
              is that the lead role is still his and the opportunity still prices like
              it: 16.9 expected points in Week 9 against a 17.5 per-game season rate.
              Sunday was production lagging inside a shrinking but intact job. The card
              says the quiet part out loud: if Corum's share holds near 40 percent for
              another week, this score goes up, not down.
            </p>
            <img class="guide-photo" src="/static/images/guides/panic-jsn.jpg" alt="Jaxon Smith-Njigba in a Seahawks uniform during a game">
            <h2 class="static-section-title">Jaxon Smith-Njigba, 2: the Relax anchor</h2>
            <p>
              Every board needs its control case, and Week 9's was the best receiver in
              fantasy football having his worst week of the season: 10 targets, 7
              catches for 51 yards, 12.1 points, in a 17 to 3 win over Arizona. His
              first eight weeks ran 26.2, 42.5, 35.4, 12.6, 22.8, 25.4, 31.3, 23.8, and
              the quiet week still came on double-digit targets. His expected points
              were 16.2 against a 20.2 per-game rate, on a league-best 27.5 actual
              points per game through Week 8. The gap was finishing, in a game Seattle
              won by running 33 times. Production lagging on elite, secure volume is
              the buy-low shape this meter exists to separate from panic, and he is the
              proof the cap still holds: a top-five player does not climb this board on
              one week of anything.
            </p>
            <h2 class="static-section-title">What would change these reads</h2>
            <p>
              The board is a snapshot with conditions attached. Jeanty and Dobbins come
              down only when the carry split reverses for two straight weeks, not when
              one of them scores a touchdown on six touches. Kraft's 7 falls the first
              week his targets return to the six-to-eight range in a normal game.
              Flowers and Henry are hostage reads: both reprice the day Baltimore's
              quarterback situation resolves, and not before. Kyren's 4 is the board's
              most honest coin flip, one more Corum week from a 6. And the Detroit
              cluster resolves together or not at all: if Goff's offense produces one
              normal week, three scores fall at once. The scores are not opinions
              about players. They are statements about roles, with the evidence
              attached, and they move when the roles do. For the rules themselves, see
              <a href="/guides/usage-over-box-score">usage over box score</a>.
            </p>
            <div class="highlight-box">
              Bottom line, Week 9: the top of the board was not about points at all.
              Two backfields flipped in Week 7 and confirmed it in Week 9, and the
              meter's job was to say so in the week it confirmed, while the league's
              most secure role sat at a 2 with his worst game of the year.
            </div>
        """,
    },

    "dynasty-outlook-washington-burden-golden": {
        "title": "Dynasty Outlook: Parker Washington vs Luther Burden III vs Matthew Golden",
        "summary": "The first Dynasty Outlook trio, from October 22, 2026: three young "
                   "receivers priced within a breath of each other, separated by target "
                   "quality, efficiency paradoxes, and touchdown debt. Discussion only.",
        "published": "2026-10-22",
        "updated": "2026-10-22",
        "category": "Guides",
        "body": """
            <p>
              This article collects the first Dynasty Outlook thread, published on
              October 22, 2026, through Week 6 of the 2026 season. The format is the one
              every later edition kept: three players at one position whose production
              sits close enough that the interesting question is not who scored more, but
              what the scoring is made of. Each player gets a headline and the analytical
              bullets from his card: expected points, target quality, efficiency, and
              touchdown debt. There is no verdict in a Dynasty Outlook, no pick and no
              ranking. The thread printed the evidence, and the closing poll asked
              readers the same question the cards ask: who you got?
            </p>
            <div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-washington.jpg\" alt=\"Parker Washington in a Jaguars uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Parker Washington</span><span class=\"do-nums\">15.3 PTS/G &middot; 14.18 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Parker Washington: the volume case</h2>
            <p>
              Washington's line through Week 6 was 15.3 points per game on 14.18 expected,
              with a 25.7 percent target share in Jacksonville's offense. The shape of
              the case is a receiver whose role grew into the team's top usage spot over
              the first six weeks, and whose production and opportunity are nearly in
              balance: he is scoring roughly what his targets say he should, with a
              small surplus rather than a debt in either direction. That balance is its
              own kind of argument. A player scoring at expectation on a rising share
              does not need regression to help or hurt him; he needs the share to hold.
              The tension on his card was never efficiency. It was whether a role built
              over six weeks, in a room whose target tree was still rearranging itself,
              is a foundation or a window. The card also carried his room context
              honestly: the usage had grown while a teammate's role shrank, and roles
              taken that way can be given back the same way.
            </p>
                        </div>
            </div><div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-burden-1022.jpg\" alt=\"Luther Burden III in a Bears uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Luther Burden III</span><span class=\"do-nums\">12.2 PTS/G &middot; 13.83 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Luther Burden III: the efficiency paradox</h2>
            <p>
              Burden's line was 12.2 points per game on 13.83 expected, with a 22.1
              percent target share, the lowest production of the three and an expected
              points line much closer to Washington's than the scoring suggests. The
              paradox on his card was a 1.00 RACR: his actual receiving production
              matched his air yards almost exactly, the profile of a receiver converting
              his opportunities at full value, paired with touchdowns owed, scoring debt
              the expected-touchdown math said should come back to him. The counterweight
              was role stability. His usage had swung hard week to week, from a featured
              week to a quiet one, in a healthy Chicago room with several mouths in it.
              So the Burden question was never talent. The per-target and per-air-yard
              numbers were the cleanest kind of good. The question was whether a role
              that volatile can hold the share long enough for the owed touchdowns and
              the efficiency to cash, or whether the swings themselves are the profile.
            </p>
                        </div>
            </div><div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-golden-1022.jpg\" alt=\"Matthew Golden in a Packers uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Matthew Golden</span><span class=\"do-nums\">16.8 PTS/G &middot; 17.14 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Matthew Golden: production at expectation, with a room caveat</h2>
            <p>
              Golden's line was the biggest of the three: 16.8 points per game on 17.14
              expected, a 25.8 percent target share, at age 23. He was producing at
              essentially exactly his opportunity, which cuts both ways in a discussion
              like this. There is no touchdown debt inflating the line and no debt owed
              back to him either; what you see is what the role currently pays. The card
              made a point of noting the production had been earned with Christian Watson
              healthy and playing, not in a thinned room, which matters for how much of
              the share to project forward. The caveat printed on his card was Jayden
              Reed's eventual return from injured reserve, the one identifiable event
              that could re-deal Green Bay's targets. Until that event arrived, the
              Golden case was the simple one: the largest role of the three, producing
              at its expected rate, in an offense that spreads the ball by design.
            </p>
            <h2 class=\"static-section-title\">The tensions the thread was really about            </div>
            </div></h2>
            <p>
              Put the three lines next to each other and the discussion writes itself.
              Washington and Golden held nearly identical target shares (25.7 and 25.8
              percent) with different shapes underneath: Washington scoring a touch
              above expectation, Golden scoring at it. Burden held the efficiency trump
              cards, the 1.00 RACR and the owed touchdowns, on the smallest and least
              stable role. Age separated them by almost nothing, 24, 22 and 23, so this
              was never an age argument. It was a stability argument: do you weight the
              player whose production is already banked on a full share, or the player
              whose per-opportunity numbers say his production has not caught up to his
              play? Every Dynasty Outlook since has been some version of that same
              question, which is why this set opened the series.
            </p>
            <h2 class=\"static-section-title\">The full lines, side by side</h2><div class=\"guide-table-scroll\"><table class=\"guide-table do-table\"><tr><th class=\"col-main\">Player</th><th class=\"num\">Pts/g</th><th class=\"num\">Expected/g</th><th class=\"col-text\">The rest of the line</th></tr><tr><td class=\"col-main\">Parker Washington</td><td class=\"num\">15.3</td><td class=\"num\">14.18</td><td class=\"col-text\">25.7% target share</td></tr><tr><td class=\"col-main\">Luther Burden III</td><td class=\"num\">12.2</td><td class=\"num\">13.83</td><td class=\"col-text\">22.1% target share, 1.00 RACR, touchdowns owed</td></tr><tr><td class=\"col-main\">Matthew Golden</td><td class=\"num\">16.8</td><td class=\"num\">17.14</td><td class=\"col-text\">25.8% target share</td></tr></table></div><p>The table is the discussion in one view: where the two point columns disagree is where the thread lived.</p>
            <h2 class=\"static-section-title\">What would change the read</h2>
            <p>
              For Washington, the share holding through the second half, against a full
              room, would settle the foundation question; a slide back toward a shared
              role would reopen it. For Burden, two or three consecutive weeks of stable
              featured usage would do more for his case than any single spike game,
              because the volatility is the case against him. For Golden, Reed's return
              was the dated event: how Green Bay's targets re-dealt in the first two
              weeks after it would say more than any projection. The thread closed with
              a 24-hour poll in the same who-you-got format the series still uses. The
              numbers above are the Week 6 snapshot the cards were built on, and they
              are kept here as they ran. Later editions are collected in
              <a href=\"/guides/dynasty-outlook-olave-flowers-mcmillan\">Dynasty Outlook: Olave, Flowers and McMillan</a>
              and the rest of the series.
            </p>
                        <div class=\"do-poll\">
              <div class=\"do-poll-q\">Who you taking?</div>
              <div class=\"do-poll-names\">Parker Washington &middot; Luther Burden III &middot; Matthew Golden</div>
              <div class=\"do-poll-note\">The thread closed with a 24-hour poll in the same who-you-got format the series still uses.</div>
            </div>
            <div class=\"highlight-box\">
              Bottom line: three receivers, three different arguments. Washington's was
              volume already earned, Burden's was efficiency waiting on a stable role,
              and Golden's was the biggest role producing exactly at expectation, with
              a teammate's return circled on the calendar.
            </div>
        """,
    },
    "dynasty-outlook-olave-flowers-mcmillan": {
        "title": "Dynasty Outlook: Chris Olave vs Zay Flowers vs Tetairoa McMillan",
        "summary": "The November 17, 2026 Dynasty Outlook: Olave's volume and touchdown "
                   "debt, Flowers scoring ahead of his opportunity, and McMillan doing "
                   "it at 23. Through Week 10, discussion only.",
        "published": "2026-11-17",
        "updated": "2026-11-17",
        "category": "Guides",
        "body": """
            <p>
              This edition of Dynasty Outlook ran on November 17, 2026, through Week 10.
              Three wide receivers within two points per game of each other (17.7, 15.9
              and 15.6 on the site payload; 16.38, 15.43 and 14.56 in the metrics
              window), at ages 26.3, 26.1 and 23.6. The set was built to be argued about:
              one player's production rests on league-level volume with touchdowns owed,
              one is scoring ahead of the opportunity he is given, and one is doing
              nearly all of it at 23 years old. As always in this series, there is no
              verdict. The evidence is the post.
            </p>
            <div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-olave.jpg\" alt=\"Chris Olave in a Saints uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Chris Olave</span><span class=\"do-nums\">16.38 PTS/G &middot; 17.57 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Chris Olave: real volume, unpaid touchdowns</h2>
            <p>
              Olave's card read: 16.38 points per game on 17.57 expected, the volume
              real at 9.7 targets per game and a 26.5 percent share, and the touchdowns
              not: 2 scored against 3.77 expected. His per-target quality was the set's
              strongest, a plus 0.34 EPA per target and a 59.8 percent success rate, the
              profile of a receiver winning his routes and moving chains when the ball
              came. The counterweight was printed on the same card: his targets had
              fallen from 12.0 per game early to 8.7 per game late, and his points had
              followed them down, 23.5 early to 11.5 late. So the Olave discussion was
              two facts pulling opposite directions. The opportunity quality and the
              touchdown debt said the production had room to grow back. The trend in the
              volume itself said the role was shrinking while everyone watched. His
              RACR of 0.68 added a third note: his quarterbacks' air yards were not all
              arriving as completions, a target-quality tax he does not control.
            </p>
                        </div>
            </div><div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/panic-flowers.jpg\" alt=\"Zay Flowers in a Ravens uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Zay Flowers</span><span class=\"do-nums\">15.43 PTS/G &middot; 13.42 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Zay Flowers: scoring ahead of the volume</h2>
            <p>
              Flowers' card read: 15.43 points per game against 13.42 expected, with 3
              touchdowns scored on 1.86 expected, which is to say his scoring was running
              ahead of his opportunity. What he does with the ball was the set's best:
              7.3 yards after the catch per catch and plus 2.69 YAC above expectation,
              both clear of the other two, on a short 7.3-yard average depth of target.
              He is a manufactured-touch and run-after-catch receiver, and the numbers
              say the manufacturing works. The tension on his card was the late split:
              22.4 points per game early, 5.6 late, a collapse that tracked Baltimore's
              quarterback room falling apart around him rather than his own role, which
              held at a 24.7 percent target share and 7.9 targets per game. His EPA per
              target, plus 0.17, and 52.1 percent success rate trailed Olave's
              per-target quality. The Flowers question was whether you price the player
              (elite after the catch, role intact) or the situation (an offense whose
              ceiling had been lowered by injury at quarterback, with his red-zone work
              at 0.67 targets per game the thinnest of the three).
            </p>
                        </div>
            </div><div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-mcmillan.jpg\" alt=\"Tetairoa McMillan in a Panthers uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Tetairoa McMillan</span><span class=\"do-nums\">14.56 PTS/G &middot; 15.78 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Tetairoa McMillan: the touchdown debt of the three, at 23</h2>
            <p>
              McMillan's card read: 14.56 points per game on 15.78 expected at age 23,
              with 3 touchdowns against 4.82 expected, the touchdown debt of the three.
              His quarterbacks posted a 101.3 rating when targeting him and he led the
              set in red-zone targets at 1.00 per game, on a 25.0 percent share and 8.7
              targets per game. His efficiency sat between the other two, plus 0.28 EPA
              per target and a 58.2 percent success rate, with a 0.76 RACR. And his trend
              pointed the other way from Olave's: 9.8 points per game early, 11.3 late,
              with targets ticking up from 7.7 to 8.0 per game. The McMillan discussion
              was the age and trajectory one. He was producing within two points of two
              26-year-olds while being owed the most touchdowns of the set and while
              his role was still growing. The counter-argument was also on the card:
              his per-catch explosiveness (3.3 YAC per catch) was modest, and a
              debt-driven case asks you to wait for touchdowns in an offense that had
              not produced many for anyone.
            </p>
            <h2 class=\"static-section-title\">The tensions the thread was really about            </div>
            </div></h2>
            <p>
              The set reduces to a question about which kind of gap you trust. Olave's
              gap was volume shrinking in real time, with the best target quality of the
              three and touchdowns owed on top. Flowers' gap was between the player and
              his situation, elite YAC numbers inside an offense in trouble. McMillan's
              gap was between present production and expected production, the largest
              touchdown debt, at the youngest age, on the only rising trend. Expected
              points framed all three: 17.57, 13.42 and 15.78, a different order than
              the actual points, which is the entire reason the series prints both.
              Production tells you what happened. Expected production, target quality,
              and the trend tell you what is straining to happen next.
            </p>
            <h2 class=\"static-section-title\">The full lines, side by side</h2><div class=\"guide-table-scroll\"><table class=\"guide-table do-table\"><tr><th class=\"col-main\">Player</th><th class=\"num\">Pts/g</th><th class=\"num\">Expected/g</th><th class=\"col-text\">The rest of the line</th></tr><tr><td class=\"col-main\">Chris Olave</td><td class=\"num\">16.38</td><td class=\"num\">17.57</td><td class=\"col-text\">9.7 targets/g, 26.5% share, +0.34 EPA/target, 59.8% success, 0.68 RACR, 2.9 YAC per catch, 0.89 red-zone targets/g, 2 TD vs 3.77 expected</td></tr><tr><td class=\"col-main\">Zay Flowers</td><td class=\"num\">15.43</td><td class=\"num\">13.42</td><td class=\"col-text\">7.9 targets/g, 24.7% share, +0.17 EPA/target, 52.1% success, 1.31 RACR, 7.3 YAC per catch, 0.67 red-zone targets/g, 3 TD vs 1.86 expected</td></tr><tr><td class=\"col-main\">Tetairoa McMillan</td><td class=\"num\">14.56</td><td class=\"num\">15.78</td><td class=\"col-text\">8.7 targets/g, 25.0% share, +0.28 EPA/target, 58.2% success, 0.76 RACR, 3.3 YAC per catch, 1.00 red-zone targets/g, 3 TD vs 4.82 expected</td></tr></table></div><p>The table is the discussion in one view: where the two point columns disagree is where the thread lived.</p>
            <h2 class=\"static-section-title\">What would change the read</h2>
            <p>
              For Olave, the target trend was the whole watch: two more weeks at the
              lower rate would turn a dip into a new role, while a return to double
              digits would make the late split a blip. For Flowers, the quarterback
              situation in Baltimore was the variable; his own usage never moved, so
              his case re-rated with his offense's health. For McMillan, the owed
              touchdowns were the test: debt that keeps growing without cashing becomes
              a profile (a receiver whose offense stalls in the red zone) rather than a
              promise. The thread closed with the series' 24-hour who-you-got poll. The
              next edition is
              <a href=\"/guides/dynasty-outlook-chase-st-brown-lamb\">Dynasty Outlook: Chase, St. Brown and Lamb</a>,
              and the format rules for the whole series are the ones in the
              <a href=\"/guides/dynasty-outlook-washington-burden-golden\">first edition</a>:
              discussion, evidence, no verdict.
            </p>
                        <div class=\"do-poll\">
              <div class=\"do-poll-q\">Who you taking?</div>
              <div class=\"do-poll-names\">Chris Olave &middot; Zay Flowers &middot; Tetairoa McMillan</div>
              <div class=\"do-poll-note\">The poll asked who you got. The cards just showed the work.</div>
            </div>
            <div class=\"highlight-box\">
              Bottom line: Olave brought the volume and the target quality, Flowers
              brought the after-catch numbers inside a broken situation, and McMillan
              brought the age, the red-zone role, and the biggest pile of unpaid
              touchdowns. The poll asked who you got. The cards just showed the work.
            </div>
        """,
    },

    "dynasty-outlook-chase-st-brown-lamb": {
        "title": "Dynasty Outlook: Ja'Marr Chase vs Amon-Ra St. Brown vs CeeDee Lamb",
        "summary": "The November 24, 2026 Dynasty Outlook: three star receivers with "
                   "three different production engines, efficiency, share, and pure "
                   "workload, through Week 11. Discussion only.",
        "published": "2026-11-24",
        "updated": "2026-11-24",
        "category": "Guides",
        "body": """
            <p>
              This edition ran on November 24, 2026, through Week 11, and it was the
              heavyweight set of the series: Ja'Marr Chase, Amon-Ra St. Brown and CeeDee
              Lamb, ages 26.7, 27.0 and 27.6, all within a year of each other, with
              production of 21.5, 20.4 and 22.0 points per game on the site payload. When
              the names are this big, the discussion is not about whether they are good.
              It is about what each player's production is made of, and which ingredient
              you trust to survive. The thread ran poll-first, the series format since
              November 20.
            </p>
            <div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-chase.jpg\" alt=\"Ja'Marr Chase in a Bengals uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Ja'Marr Chase</span><span class=\"do-nums\">20.19 PTS/G &middot; 16.91 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Ja'Marr Chase: efficiency with a rising late split</h2>
            <p>
              Chase's card read: 20.19 points per game on 16.91 expected, with 7
              touchdowns against 5.44 expected, and the late split rising, 61.7 yards per
              game early to 139.0 late. His plus 0.47 EPA per target and 3.13 yards of
              separation were the set's strongest per-target marks, with plus 1.65 YAC
              above expectation on top. Read together, that is a receiver winning at
              every stage of the play: getting open, producing after the catch, and
              scoring ahead of his touchdown expectation. The context printed with the
              set mattered too: his data window came mostly without his starting
              quarterback and with his running mate healthy, so the production was not
              an injury artifact in either direction, and he returned from a one-game
              suspension in Week 13 with the quarterback back. The tension on the Chase
              card was the expected points themselves: at 16.91, his opportunity line
              was the lowest of the three, which means his production carried the
              largest efficiency surplus of the set, and efficiency surpluses are the
              thing skeptics always ask to see twice.
            </p>
                        </div>
            </div><div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-stbrown.jpg\" alt=\"Amon-Ra St. Brown in a Lions uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Amon-Ra St. Brown</span><span class=\"do-nums\">19.81 PTS/G &middot; 18.06 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Amon-Ra St. Brown: the share and the red zone</h2>
            <p>
              St. Brown's card read: 19.81 points per game on 18.06 expected, a 29.5
              percent target share and 1.90 red-zone targets per game, with a 1.02 RACR
              that led the three and 8 touchdowns against 6.16 expected. His is the
              possession engine: the highest share of the set, near-total conversion of
              his air yards, and a red-zone role that keeps his touchdown floor sturdy.
              One correction is worth keeping, because it shows the series' standard:
              an early draft of his card claimed he led the set in red-zone work, and
              the numbers said otherwise, Lamb at 1.91 per game against his 1.90, so
              the claim came out. The tension on his card was
              the trend: targets dipped from 11.7 per game early to 7.0 per game late,
              and the points followed, 25.3 down to 19.0. A share that large does not
              usually shrink quietly, so the discussion on his card was whether the dip
              was a month of game scripts or the first sign of Detroit's target tree
              genuinely re-dealing.
            </p>
                        </div>
            </div><div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-lamb.jpg\" alt=\"CeeDee Lamb in a Cowboys uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">CeeDee Lamb</span><span class=\"do-nums\">22.93 PTS/G &middot; 22.99 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">CeeDee Lamb: the workload engine</h2>
            <p>
              Lamb's card read: 22.93 points per game on 22.99 expected, the volume
              leading the three at 12.1 targets and 100.7 yards per game, and the
              scoring sitting right at expectation, 9 touchdowns against 8.91 expected.
              His plus 0.25 EPA per target trailed the three, and the card said what
              that means plainly: the points are workload, not per-target efficiency.
              Whether that is a criticism depends on your theory of what lasts. Workload
              this size is a coaching staff's revealed preference, renewed weekly, and
              production that matches expectation almost exactly is the easiest kind to
              project. The counter-argument was printed too: a player producing at
              expectation has no debt coming back to lift him, and if the volume ever
              normalizes toward the league's other WR1s, there is no efficiency cushion
              underneath. His was the highest expected-points line of the three by a
              wide margin (22.99 against 18.06 and 16.91), and in a series built on the
              gap between points and expected points, Lamb's gap was zero, which made
              him the control case: this is what a fully priced superstar looks like.
            </p>
            <h2 class=\"static-section-title\">The tensions the thread was really about            </div>
            </div></h2>
            <p>
              Three engines, three failure modes to imagine. Chase's production leaned
              on per-target brilliance (plus 0.47 EPA per target, the separation
              number) on the set's smallest opportunity base. St. Brown's leaned on
              share and red-zone equity, with a target trend pointing down for the first
              time. Lamb's leaned on the largest workload in the set producing exactly
              what it should. Age gave nobody an edge. The series does not answer which
              engine you should prefer, because the honest answer is that it depends on
              what you think repeats: separation and efficiency, target share, or raw
              designed volume. The cards put the three answers side by side with the
              numbers attached, and the poll collected the league's answer.
            </p>
            <h2 class=\"static-section-title\">The full lines, side by side</h2><div class=\"guide-table-scroll\"><table class=\"guide-table do-table\"><tr><th class=\"col-main\">Player</th><th class=\"num\">Pts/g</th><th class=\"num\">Expected/g</th><th class=\"col-text\">The rest of the line</th></tr><tr><td class=\"col-main\">Ja'Marr Chase</td><td class=\"num\">20.19</td><td class=\"num\">16.91</td><td class=\"col-text\">+0.47 EPA/target, 3.13 yards of separation, +1.65 YAC above expectation, 7 TD vs 5.44 expected</td></tr><tr><td class=\"col-main\">Amon-Ra St. Brown</td><td class=\"num\">19.81</td><td class=\"num\">18.06</td><td class=\"col-text\">29.5% target share, 1.02 RACR, 1.90 red-zone targets/g, 8 TD vs 6.16 expected</td></tr><tr><td class=\"col-main\">CeeDee Lamb</td><td class=\"num\">22.93</td><td class=\"num\">22.99</td><td class=\"col-text\">12.1 targets/g, 100.7 yards/g, +0.25 EPA/target, 1.91 red-zone targets/g, 9 TD vs 8.91 expected</td></tr></table></div><p>The table is the discussion in one view: where the two point columns disagree is where the thread lived.</p>
            <h2 class=\"static-section-title\">What would change the read</h2>
            <p>
              For Chase, the opportunity base was the watch: if his expected points rose
              toward the other two with the quarterback back, the efficiency surplus
              would meet a bigger role. For St. Brown, the target trend was the whole
              story: a return to double-digit targets would close the discussion, and
              another month at seven would reopen it louder. For Lamb, nothing needed to
              change, which was itself the point of his card: his read only moves if
              the workload does. The edition ran on X as a poll-first thread and on
              Facebook as a photo set, and it is collected here with the Week 11
              numbers as they ran. The series continues in
              <a href=\"/guides/dynasty-outlook-burden-tate-golden\">Dynasty Outlook: Burden, Tate and Golden</a>,
              and the method behind the expected-points lines is the one in
              <a href=\"/guides/reading-advanced-metrics\">reading advanced metrics</a>.
            </p>
                        <div class=\"do-poll\">
              <div class=\"do-poll-q\">Who you taking?</div>
              <div class=\"do-poll-names\">Ja'Marr Chase &middot; Amon-Ra St. Brown &middot; CeeDee Lamb</div>
              <div class=\"do-poll-note\">The thread ran poll-first, the series format since November 20.</div>
            </div>
            <div class=\"highlight-box\">
              Bottom line: Chase won his targets, St. Brown owned his share and the red
              zone, and Lamb simply got more of everything and converted it at exactly
              the expected rate. Three superstars, three engines, and a poll that had
              to pick a favorite anyway.
            </div>
        """,
    },
    "dynasty-outlook-burden-tate-golden": {
        "title": "Dynasty Outlook: Luther Burden III vs Carnell Tate vs Matthew Golden",
        "summary": "The December 1, 2026 Dynasty Outlook: the young receivers set, a "
                   "YAC engine cooling off, a per-target riser, and the set's biggest "
                   "role carrying scoring debt. Through Week 12, discussion only.",
        "published": "2026-12-01",
        "updated": "2026-12-01",
        "category": "Guides",
        "body": """
            <p>
              This edition ran on December 1, 2026, through Week 12: Luther Burden III
              (age 22.9), Carnell Tate (21.8) and Matthew Golden (23.3), the young set of
              the series, with production of 13.4, 12.6 and 16.3 points per game on the
              site payload. Two of the three, Burden and Golden, had opened the series
              back in October in the
              <a href=\"/guides/dynasty-outlook-washington-burden-golden\">first Dynasty Outlook</a>,
              and six weeks later the same players made a new discussion, because their
              numbers had moved in opposite directions. A dynasty outlook is a snapshot
              with a date on it. This is the December 1 snapshot.
            </p>
            <div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-burden-1201.jpg\" alt=\"Luther Burden III in a Bears uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Luther Burden III</span><span class=\"do-nums\">13.37 PTS/G &middot; 12.61 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Luther Burden III: the YAC engine, cooling</h2>
            <p>
              Burden's card read: 13.37 points per game sits above 12.61 expected, with
              4 touchdowns against 3.33 expected, and the YAC engine doing work his 6.9
              targets per game do not explain: plus 2.20 yards after the catch above
              expectation, 6.8 yards after the catch per catch. His 1.14 RACR led the
              three, the same efficiency signature his October card carried, a receiver
              converting air yards at better than face value and then adding yards the
              throw never promised. The cooling was printed on the same card: his late
              split had eased from 11.8 points per game early to 10.5 late, so the
              discussion was a familiar one for him. The per-opportunity talent lines
              (RACR, YAC above expectation) stayed elite-looking while the size of the
              opportunity stayed modest and, lately, slightly shrinking. In October the
              question was whether the role would stabilize. In December the role was
              stable-ish and the question had narrowed: stable at what size?
            </p>
                        </div>
            </div><div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-tate.jpg\" alt=\"Carnell Tate in a Titans uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Carnell Tate</span><span class=\"do-nums\">12.58 PTS/G &middot; 12.13 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Carnell Tate: the per-target riser</h2>
            <p>
              Tate's card read: 12.58 points per game on 12.13 expected, with the set's
              best per-target line: plus 0.25 EPA per target, a 55.4 percent success
              rate and a 108.0 quarterback rating when targeted. His red-zone work was
              the thinnest of the three at 0.44 targets per game, with 2 touchdowns
              against 2.04 expected, so his scoring carried no debt in either direction.
              What moved his card was the late split: 41.0 yards per game early jumping
              to 89.3 late, a production line that had more than doubled while the
              per-target quality stayed on top of the set. The Tate discussion was the
              trajectory one. A 21-year-old whose targets are the most efficient in the
              set and whose yardage is climbing steeply is the profile the series
              exists to argue about, because the counter-argument is sample size: the
              late split is a handful of weeks, and red-zone equity that small caps the
              touchdown ceiling until the role grows into it.
            </p>
                        </div>
            </div><div class=\"do-card\">
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-golden-1201.jpg\" alt=\"Matthew Golden in a Packers uniform during a game\">
            <div class=\"do-namebar\"><span class=\"do-name\">Matthew Golden</span><span class=\"do-nums\">16.44 PTS/G &middot; 17.49 EXP/G</span></div>
            <div class=\"do-body\">
            <h2 class=\"static-section-title\">Matthew Golden: the biggest role, still carrying debt</h2>
            <p>
              Golden's card read: 16.44 points per game trails 17.49 expected, and 5
              touchdowns against 6.55 expected leaves scoring debt even as his 9.6
              targets and 81.1 yards per game led the three. The deep role came with its
              costs printed alongside: a 14.42 average depth of target with a 55.7
              percent catch rate and a 0.60 RACR, both trailing the three. That is the
              deep-threat bargain in numbers: the targets are worth more each and
              convert less often, and the air yards arrive as production at sixty cents
              on the dollar. Against his October card, the shape had changed in an
              interesting way. Then, he produced almost exactly at expectation on the
              set's biggest share. By December the role had grown further and the
              production had slipped just under it, leaving the largest expected-points
              line of the three (17.49) with a gap still to close. The caveat from
              October, a teammate's return re-dealing the targets, had played out
              without costing him the role, which is itself evidence, of the quieter
              kind.
            </p>
            <h2 class=\"static-section-title\">The tensions the thread was really about            </div>
            </div></h2>
            <p>
              The set arranged itself around one axis: role size against per-target
              quality. Golden held the role (9.6 targets a game, 81.1 yards a game, the
              top expected line) with the set's weakest conversion numbers. Tate held
              the quality (best EPA per target, best success rate, best rating when
              targeted) on the set's smallest scoring base, with the steepest late
              climb. Burden sat between them in age and argument, the YAC-and-RACR
              profile on a mid-size role that had lately cooled. None of the three
              carried real touchdown debt except Golden, and his was the modest kind
              (5 against 6.55 expected) that a single two-score week erases. The series
              does not pick. It prints the axis and lets the poll argue about which end
              of it wins.
            </p>
            <h2 class=\"static-section-title\">The full lines, side by side</h2><div class=\"guide-table-scroll\"><table class=\"guide-table do-table\"><tr><th class=\"col-main\">Player</th><th class=\"num\">Pts/g</th><th class=\"num\">Expected/g</th><th class=\"col-text\">The rest of the line</th></tr><tr><td class=\"col-main\">Luther Burden III</td><td class=\"num\">13.37</td><td class=\"num\">12.61</td><td class=\"col-text\">6.9 targets/g, 1.14 RACR, +2.20 YAC above expectation, 4 TD vs 3.33 expected</td></tr><tr><td class=\"col-main\">Carnell Tate</td><td class=\"num\">12.58</td><td class=\"num\">12.13</td><td class=\"col-text\">+0.25 EPA/target, 55.4% success, 108.0 rating when targeted, 0.44 red-zone targets/g, 2 TD vs 2.04 expected</td></tr><tr><td class=\"col-main\">Matthew Golden</td><td class=\"num\">16.44</td><td class=\"num\">17.49</td><td class=\"col-text\">9.6 targets/g, 81.1 yards/g, 14.42 aDOT, 55.7% catch rate, 0.60 RACR, 5 TD vs 6.55 expected</td></tr></table></div><p>The table is the discussion in one view: where the two point columns disagree is where the thread lived.</p>
            <h2 class=\"static-section-title\">What would change the read</h2>
            <p>
              For Burden, target growth was the tell: his per-catch numbers had done
              their part for two editions running, and only volume could change his
              tier of discussion. For Tate, the red-zone line was the one to watch: a
              rising role usually reaches the red zone last, and if his 0.44 per game
              climbed, the touchdown ceiling on his card would move with it. For Golden,
              the catch rate was the hinge: the same deep role at a few points higher
              conversion turns his RACR argument from a caveat into a footnote, while
              another month under expectation would make the debt the story. The thread
              ran poll-first on X and as a photo set on Facebook, and the numbers above
              are the through-Week-12 lines as they ran. The series' method, printing
              points next to expected points and letting the gap argue, is the same one
              in <a href=\"/guides/usage-over-box-score\">usage over box score</a>.
            </p>
                        <div class=\"do-poll\">
              <div class=\"do-poll-q\">Who you taking?</div>
              <div class=\"do-poll-names\">Luther Burden III &middot; Carnell Tate &middot; Matthew Golden</div>
              <div class=\"do-poll-note\">The thread ran poll-first on X. The series does not pick; it lets the poll argue.</div>
            </div>
            <div class=\"highlight-box\">
              Bottom line: Golden brought the role, Tate brought the per-target quality
              and the climb, and Burden brought the after-catch engine on a role still
              deciding its size. The youngest set of the series, and the one where the
              next six weeks had the most to say.
            </div>
        """,
    },

    "trade-windows-week-7": {
        "title": "Trade Windows: Week 7",
        "summary": "The Week 7 Trade Windows board, from October 27, 2026: the buys, "
                   "the sells, the holds, and the trap, each graded on production "
                   "against opportunity against price.",
        "published": "2026-10-27",
        "updated": "2026-10-27",
        "category": "Weekly Decisions",
        "body": """
            <p>
              Trade Windows is the series that prices the gap between what a player is
              scoring and what his opportunity says he should score, because that gap is
              where trades are won. A buy window opens when production trails
              opportunity and the market price has followed the production down. A sell
              window opens when production runs ahead of the role that produced it. A
              hold is a player whose three lines, production, opportunity and price,
              agree with each other. This article collects the Week 7 board, published
              October 27, 2026, with the numbers as they ran. The framework behind it is
              the same one in our
              <a href=\"/guides/buy-low-sell-high\">buy-low and sell-high guide</a>, applied
              player by player.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/windows-mwilson.jpg\" alt=\"Michael Wilson in a Cardinals uniform during a game\">
            <div class=\"tw-group tw-trap\"><span class=\"tw-tick\"></span><span class=\"tw-group-label\">The trap</span><span class=\"tw-verdict\">Trap</span></div>
            <h2 class=\"static-section-title\">The trap: Michael Wilson</h2>
            <p>
              The biggest gap on the board belonged to Michael Wilson: 11.7 points per
              game scored against 18.1 expected, a 6.4-point hole that in most weeks
              would headline the buy section. The board called him the trap instead,
              and the reason is the lesson of the whole series. His target share had
              still fallen 8.6 points. A buy window needs the opportunity line rising
              or at least holding while the production lags. Wilson's opportunity was
              shrinking underneath the gap, which means the expected points themselves
              were built on a role he was in the process of losing. A gap that big is
              not automatically an opportunity. Sometimes it is the market correctly
              pricing a role change before the expected-points model finishes admitting
              it. The board printed the trap at the top of the post, above the buys,
              because it is the mistake the series most wants to save you from: buying
              the discount without checking whether the job still exists.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-lamb.jpg\" alt=\"CeeDee Lamb in a Cowboys uniform during a game\">
            <div class=\"tw-group tw-buy\"><span class=\"tw-tick\"></span><span class=\"tw-group-label\">Buy before the window</span><span class=\"tw-verdict\">Buy</span></div>
            <h2 class=\"static-section-title\">The buys: Lamb, Kincaid, and Meyers</h2>
            <p>
              CeeDee Lamb was the unusual buy, a star whose window was about timing
              rather than price. His scoring sat exactly at his expected level, 22.2
              points per game against 22.1 expected, so there was no discount to buy.
              What there was: a role that had just expanded, 46 percent of Dallas's
              targets in Week 7, ahead of a softer slate of defenses. The board's line
              was that Lamb was at his level, not on sale, and the buy case was buying
              the slate and the expanded role before the production line moved to match
              them. Not every window is a discount. Some are a schedule and a target
              share arriving at the same time.
            </p>
            <p>
              Dalton Kincaid and Jakobi Meyers were the classic shape: role spikes with
              touchdown debt. Both had seen their roles jump, and both had scored zero
              touchdowns on real expected volume, Kincaid 0 on 1.3 expected touchdowns,
              Meyers 0 on 1.5. Touchdown debt on a growing role is the cleanest buy
              signal the series tracks, because it needs no projection heroics: the
              player keeps his new job, the touchdowns arrive at anything like the
              expected rate, and the production line closes the gap on its own. The
              risk is the mirror of the Wilson trap, which is why the role trend is
              printed with the debt. Debt on a shrinking role is not debt. It is a
              farewell.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/windows-watson.jpg\" alt=\"Christian Watson in a Packers uniform during a game\">
            <div class=\"tw-group tw-sell\"><span class=\"tw-tick\"></span><span class=\"tw-group-label\">Sell before the window</span><span class=\"tw-verdict\">Sell</span></div>
            <h2 class=\"static-section-title\">The sells: Watson and Stevenson</h2>
            <p>
              Christian Watson was the sell, and his case was the arithmetic of excess:
              6 touchdowns scored on 3.5 expected, while his target share fell from 25.8
              percent to 21.6 percent. The scoring was ahead of the role, which is the
              precise definition of a sell window: the market prices the points, the
              points were produced by touchdown variance, and the role underneath them
              was quietly getting smaller. Selling that shape does not require the
              player to become bad. It only requires his production to return to what
              his opportunity pays, which for Watson meant giving back the two and a
              half touchdowns he was borrowing.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/windows-stevenson.jpg\" alt=\"Rhamondre Stevenson in a Patriots uniform during a game\">
            <p>
              Rhamondre Stevenson joined Watson on the sell side, on the same shape:
              opportunity and production pointing in opposite directions, the price
              still reflecting the points while the role that produced them is what is
              actually for sale. The discipline is symmetric: the three-series check
              that keeps you from buying a trap keeps you from holding a sell because
              his last month looked fine.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/windows-nabers.jpg\" alt=\"Malik Nabers in a Giants uniform during a game\">
            <div class=\"tw-group tw-hold\"><span class=\"tw-tick\"></span><span class=\"tw-group-label\">Hold through it</span><span class=\"tw-verdict\">Hold</span></div>
            <h2 class=\"static-section-title\">The holds: Nabers, Cook, Henry, and Burden</h2>
            <p>
              Holds are the board's least glamorous and most useful section, because
              most good players, most weeks, are holds, and the costliest trade mistake
              is churning a player whose lines agree. Malik Nabers was a hold on a board
              where the companion usage data had him finally getting the ball, targets
              rising from 6.3 to 14.7 per game: when opportunity is expanding that fast,
              you do not sell the production that has not caught up, and you do not need
              to buy what you already own. James Cook was a hold because the level was
              earned: his rush share had climbed from 64 percent to 72 percent, so his
              production rested on a growing job rather than a hot streak. Hunter Henry
              held his spot on the same logic, a tight end whose role supported his
              price. And Luther Burden III was a hold, not a sell, a distinction the
              board took care to print: 10.4 yards per target in a part-time role is a
              player whose efficiency argues for patience while the role decides what
              it is, not a sell-high, because there was no inflated production line to
              sell. Selling an efficient part-time player is how managers donate the
              breakout to the rest of the league.
            </p>
            <h2 class=\"static-section-title\">What would change these windows</h2>
            <p>
              Windows are dated by design. Week 7's conditions: Wilson's trap closed
              the week his target share stabilized; a gap that big
              on a holding role becomes the buy of the season. Kincaid's and Meyers'
              windows closed when the touchdowns arrived, because the debt was the
              discount. Watson's sell window closed when his production fell back to
              his opportunity line, as sell windows do, either by the points dropping
              or the role recovering. The method is the durable part, and it is the
              same three questions every week: what is he scoring, what should the role
              pay, and which of the two is the price following? When the price follows
              the wrong line, there is a window. The
              <a href=\"/guides/evaluating-a-trade\">trade evaluation guide</a> walks
              through pricing the deal once you have found one.
            </p>
            <div class=\"highlight-box\">
              Bottom line, Week 7: buy the role that grew before its touchdowns arrive,
              sell the touchdowns that arrived before the role shrank, hold the players
              whose three lines agree, and never buy a gap whose job is disappearing.
              The biggest discount on the board was the trap. It usually is.
            </div>
        """,
    },
    "carnell-tate-trade-polls": {
        "title": "Player vs Player: The Carnell Tate Trade Polls",
        "summary": "Eight real trade packages from the trade database, all priced "
                   "against Carnell Tate, put to a vote on December 9, 2026. The "
                   "packages, the tensions inside each one, and no verdict from us.",
        "published": "2026-12-09",
        "updated": "2026-12-09",
        "category": "Trade Case Studies",
        "body": """
            <p>
              On December 9, 2026, we ran a thread of eight polls, twenty-four hours
              each, built from a simple observation: real trades involving Carnell Tate
              kept appearing in the trade database, and every one of them asked the same
              question in a different shape. What is a young receiver with Tate's profile
              actually worth when the other side is a star, a package, or a pile of
              picks? The packages below are the real trades the polls were built from,
              in the order they ran, with one exception noted where it belongs. As in
              our <a href=\"/guides/dynasty-outlook-burden-tate-golden\">Dynasty Outlook</a>
              series, this article prints the evidence and the tensions. It does not
              print a verdict. The polls were the verdict, and they belonged to the
              readers.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-tate.jpg\" alt=\"Carnell Tate in a Titans uniform during a game\">
            <h2 class=\"static-section-title\">The Tate profile every package is pricing</h2>
            <p>
              Every poll in the thread is a referendum on the same player, so start with
              what that player is. Tate's rookie production was efficiency-driven, not
              volume-driven: 7.4 targets per game and only 3 touchdowns, with the
              scoring built on big plays rather than a target hog's diet. A week before
              the polls, his Dynasty Outlook card had him at 12.58 points per game on
              12.13 expected, with the set's best per-target line: plus 0.25 EPA per
              target, a 55.4 percent success rate, a 108.0 rating when targeted, and a
              late split that had jumped from 41.0 yards per game early to 89.3 late.
              That profile is exactly the kind markets argue about. The per-target
              numbers say star. The volume says the star has not been fed like one yet.
              Every package below is those two sentences wearing a price tag.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/tate-wilson.jpg\" alt=\"Garrett Wilson in a Jets uniform during a game\">
            <h2 class=\"static-section-title\">Polls one and two: the star test and the neighbor test</h2>
            <div class=\"poll-vs\">
              <div class=\"poll-vs-head\">Poll one &middot; the star test</div>
              <div class=\"poll-vs-sides\"><div class=\"poll-side\">Carnell Tate</div><span class=\"poll-vs-badge\">VS</span><div class=\"poll-side right\">Garrett Wilson + a 2028 first-round pick</div></div>
            </div>
            <div class=\"poll-vs\">
              <div class=\"poll-vs-head\">Poll two &middot; the neighbor test</div>
              <div class=\"poll-vs-sides\"><div class=\"poll-side\">Carnell Tate</div><span class=\"poll-vs-badge\">VS</span><div class=\"poll-side right\">Matthew Golden</div></div>
            </div>
            <p>
              The thread opened with the biggest swing: Tate against Garrett Wilson plus
              a 2028 first-round pick. That package prices Tate not as a promising young
              receiver but as a franchise piece, because Wilson plus a first is what
              proven WR1s cost. Voting for the Tate side was voting that the efficiency
              profile and the age curve close the entire gap to an established star,
              plus the pick. Voting against it required no Tate skepticism at all, just
              arithmetic. The second poll was the opposite shape: Tate against Matthew
              Golden, straight up. Golden was the one pairing in the thread that was not
              a completed trade from the database; he was included because he was the
              receiver priced right next to Tate, the neighbor test. Neighbor polls are
              the purest in the format: no picks, no packages, just two profiles at the
              same price, and your answer reveals which shape of production you trust,
              Golden's volume-led line (the biggest role in their shared Dynasty Outlook
              set, producing near expectation) against Tate's efficiency-led one.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/tate-egbuka.jpg\" alt=\"Emeka Egbuka in a Buccaneers uniform during a game\">
            <h2 class=\"static-section-title\">Polls three and four: the package tests</h2>
            <div class=\"poll-vs\">
              <div class=\"poll-vs-head\">Poll three &middot; the package tests</div>
              <div class=\"poll-vs-sides\"><div class=\"poll-side\">Carnell Tate + a 2027 third</div><span class=\"poll-vs-badge\">VS</span><div class=\"poll-side right\">Emeka Egbuka + a 2027 first</div></div>
            </div>
            <div class=\"poll-vs\">
              <div class=\"poll-vs-head\">Poll four &middot; the package tests</div>
              <div class=\"poll-vs-sides\"><div class=\"poll-side\">Carnell Tate + Chuba Hubbard</div><span class=\"poll-vs-badge\">VS</span><div class=\"poll-side right\">Justin Jefferson + Isaiah Likely</div></div>
            </div>
            <p>
              Poll three paired Tate plus a 2027 third against Emeka Egbuka plus a 2027
              first. This is the classic young-receiver swap with a pick doing the
              talking: the two receivers are close enough in profile that the first-round
              pick becomes the argument, and the question is whether Tate's per-target
              edge over a peer is worth a first. Poll four went bigger: Tate plus Chuba
              Hubbard against Justin Jefferson plus Isaiah Likely. Two starters against
              a superstar and a tight end. Package polls like this one test the oldest
              dynasty tension there is, depth against ceiling, with real names attached:
              the Tate side starts two players every week, the Jefferson side starts
              the best player in the deal and a dart at the thinnest position. There is
              no calculator answer to that question, which is precisely why it was a
              poll and not a post with a verdict. Our
              <a href=\"/guides/evaluating-a-trade\">trade evaluation guide</a> covers how
              to price the two shapes against each other in your own league.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/tate-jefferson.jpg\" alt=\"Justin Jefferson in a Vikings uniform during a game\">
            <h2 class=\"static-section-title\">Polls five and six: the other superstar, and the picks</h2>
            <div class=\"poll-vs\">
              <div class=\"poll-vs-head\">Poll five &middot; the other superstar</div>
              <div class=\"poll-vs-sides\"><div class=\"poll-side\">Carnell Tate + DeVonta Smith</div><span class=\"poll-vs-badge\">VS</span><div class=\"poll-side right\">Puka Nacua</div></div>
            </div>
            <div class=\"poll-vs\">
              <div class=\"poll-vs-head\">Poll six &middot; the picks</div>
              <div class=\"poll-vs-sides\"><div class=\"poll-side\">Carnell Tate + a 2028 second</div><span class=\"poll-vs-badge\">VS</span><div class=\"poll-side right\">2028 and 2029 first-round picks</div></div>
            </div>
            <p>
              Poll five ran Tate plus DeVonta Smith against Puka Nacua. Smith is the
              interesting half of that package: a proven high-end receiver as the
              second piece means the Tate side is not a lottery ticket, it is a
              starting lineup, and the poll asks whether two strong starters out-weigh
              one top-of-the-position star. Poll six stripped the players out entirely:
              Tate plus a 2028 second against two first-round picks, 2028 and 2029. That
              is the purest market question in the thread, a young receiver's present
              value against the two most liquid assets in dynasty, and it doubles as a
              rebuild-versus-contend referendum. A contender prices Tate's next three
              seasons. A rebuilder prices the picks' optionality. Both are right, for
              different rosters, which is why the same package can be a win on both
              sides and why the series prints packages instead of grades.
            </p>
            <img class=\"guide-photo\" src=\"/static/images/guides/outlook-golden-1022.jpg\" alt=\"Matthew Golden in a Packers uniform during a game\">
            <h2 class=\"static-section-title\">Polls seven and eight: the prospect test and the rematch</h2>
            <div class=\"poll-vs\">
              <div class=\"poll-vs-head\">Poll seven &middot; the prospect test</div>
              <div class=\"poll-vs-sides\"><div class=\"poll-side\">Carnell Tate</div><span class=\"poll-vs-badge\">VS</span><div class=\"poll-side right\">Jeremiyah Love</div></div>
            </div>
            <div class=\"poll-vs\">
              <div class=\"poll-vs-head\">Poll eight &middot; the rematch</div>
              <div class=\"poll-vs-sides\"><div class=\"poll-side\">Carnell Tate + a 2028 third</div><span class=\"poll-vs-badge\">VS</span><div class=\"poll-side right\">Luther Burden III</div></div>
            </div>
            <p>
              Poll seven was Tate against Jeremiyah Love, a receiver against a running
              back prospect, the cross-position version of the argument: Tate's
              efficiency profile against the scarcest profile in the rookie market.
              Poll eight closed the thread where the month began: Tate plus a 2028
              third against Luther Burden III. Burden and Tate had shared a Dynasty
              Outlook set eight days earlier, with Burden's card built on yards after
              the catch (plus 2.20 above expectation, a set-leading 1.14 RACR) and
              Tate's on per-target quality (plus 0.25 EPA per target, a 108.0 rating
              when targeted). The poll was that article turned into a question: the YAC
              engine or the route winner, with a third-round pick balancing the scales.
              Closing a thread with the rematch is the format at its best, because the
              voters had just read both cards.
            </p>
            <h2 class=\"static-section-title\">What the thread was really measuring</h2>
            <p>
              Eight polls, one player, and the thread adds up to a market survey of a
              single question: how much of Tate's price is the efficiency, and how much
              is the volume that has not arrived yet? The packages were chosen to attack
              that question from every side: against a star plus a pick, against his
              pricing neighbor, against a peer plus a first, against superstars with
              depth attached, against pure picks, against a prospect at another
              position, and against the receiver his own Outlook set paired him with.
              Answering all eight located your own price for the profile, and the
              profile is the repeatable part: the next young receiver who produces on
              efficiency before volume will get the same eight questions from this
              market, and the answers will split the same way, between the managers
              who pay for what a player is per target and the managers who wait to pay
              until the targets arrive. The
              <a href=\"/guides/dynasty-trade-value\">trade value guide</a> explains why
              both camps can be rational at the same price.
            </p>
            <div class=\"highlight-box\">
              Bottom line: the Tate polls were never really about one receiver. They
              were a price check on a profile, efficiency before volume, run eight
              different ways against real packages from real trades. The market argued
              for twenty-four hours per poll. That argument is the content.
            </div>
        """,
    },
    "dynasty-offseason-calendar": {
        "title": "The Dynasty Offseason Calendar: What to Do and When",
        "summary": "The dynasty offseason runs on a rhythm: audit in winter, watch free agency in spring, convert picks at the draft, and buy quiet in summer. What to do in each window.",
        "published": "2026-12-24",
        "updated": "2026-12-24",
        "category": "Roster Construction",
        "body": """
            <p>
              Dynasty leagues are won in the months when nothing is happening on the
              field. The season rewards the manager who set lineups well for seventeen
              weeks. The offseason rewards the manager who understood the calendar:
              when prices sleep, when news moves them, and when a pick is worth the
              most it will ever be worth. Every window below asks for a different kind
              of move, and doing the right move in the wrong window is how value leaks
              out of a roster all winter.
            </p>
            <h2 class="static-section-title">December and January: audit before you act</h2>
            <p>
              The first job is honesty, not trading. Sort your roster by window, not by
              name: who helps you win in the next two seasons, who is a hold because his
              value is likely to rise, and who is production you are renting without a
              title to spend it on. The end of a season is when aging veterans carry
              their highest remaining price, because contenders just watched them score
              in the playoffs. It is also when your leaguemates are most emotional
              about their own rosters, which cuts both ways: the manager who lost the
              final will pay for a proven starter, and the manager who won it will sell
              you his depth at a discount because he is already looking at next year.
            </p>
            <p>
              Do the unglamorous work in this window too. Check contract and keeper
              deadlines in your league rules, clear the dead weight from the end of
              your bench before your league's roster cuts, and write down the three
              moves you actually want to make before the market heats up. An offseason
              plan written in January survives March. A plan improvised in a group
              chat usually becomes someone else's good trade.
            </p>
            <h2 class="static-section-title">February: the combine and the setup trades</h2>
            <p>
              February is information season for the incoming class. The combine does
              not change what a prospect was in college, but it changes what the
              market believes, and dynasty prices follow belief before they follow
              film. Players rise and fall on measurements and testing, and rookie pick
              values start to firm up as the class takes shape. If you hold early
              picks, this is the window to learn the class properly, position by
              position, before your leaguemates start pricing picks off highlight
              clips.
            </p>
            <p>
              It is also a quiet trade window. Managers are paying less attention, and
              the players whose situations are about to change in free agency can
              still be bought at their old prices. A running back whose team is about
              to lose its starter, a receiver whose target competition is about to
              leave in free agency: February is the last month those prices are set
              by last season's depth chart.
            </p>
            <h2 class="static-section-title">March and April: free agency moves the board</h2>
            <p>
              NFL free agency is the loudest repricing event of the offseason. Every
              signing redraws a depth chart somewhere, and dynasty values move on the
              depth chart, not on the contract headline. When a starter changes teams,
              three prices move at once: his own, the backup he left behind, and the
              player whose role he just took. The managers who profit are the ones who
              mapped those chains in advance, because the first hour after a signing
              is when the old prices are still sitting in trade offers.
            </p>
            <p>
              The NFL Draft closes this window, and it is where rookie picks reach
              their peak. A pick is a range of outcomes, and the range never feels
              narrower or safer than it does on draft week, which is exactly why that
              is the most expensive week to buy one and the richest week to sell one.
              If you plan to convert picks into proven players, do it into the draft,
              not after it. The same pick buys less the moment it turns into a name,
              because the name can disappoint in a way a pick never could.
            </p>
            <h2 class="static-section-title">May through August: the quiet market</h2>
            <p>
              After the draft, prices go to sleep. Rookies who landed badly drift down
              as managers stare at depth charts, veterans with no news drift down
              because nobody is thinking about October, and the managers who win this
              window are simply the ones still paying attention. Buy the post-draft
              dip on prospects you liked before their landing spots scared people off,
              as long as the spot is a delay and not a wall. Sell nothing out of
              boredom. Summer is when the worst dynasty trades get made, because
              there is no football to argue with a bad idea.
            </p>
            <p>
              Training camp and the preseason are the last information window before
              prices lock for the season. Roles get confirmed or quietly taken away,
              and the depth chart news that matters is about who runs with the first
              team, not who scores in an exhibition. Keep a short list of the players
              whose value hinges on camp, and be ready to move in the first week the
              news lands, in either direction.
            </p>
            <h2 class="static-section-title">The calendar is the strategy</h2>
            <p>
              None of these windows requires a prediction. They require knowing which
              kind of price you are looking at: a winter price set by emotion, a
              spring price set by news, a draft price set by hope, or a summer price
              set by neglect. Match the move to the window and the offseason stops
              being downtime. It becomes the part of the year where your roster gets
              cheaper to build than everyone else's. The
              <a href="/guides/dynasty-rebuild-strategy">rebuild strategy guide</a>
              covers the teardown version of this calendar, and the
              <a href="/guides/rookie-pick-values-offseason">rookie pick values guide</a>
              prices the draft window in detail.
            </p>
            <div class="highlight-box">
              Bottom line: audit in winter, buy situations in February, let free
              agency and the draft reprice everyone else's roster, and spend the
              quiet summer buying what the market got bored of.
            </div>
        """,
    },
    "selling-aging-veterans": {
        "title": "Selling Aging Veterans Before the Cliff",
        "summary": "An aging veteran's price falls before his production does. How to spot the sell window, what to ask for, and when the right move is to hold him instead.",
        "published": "2026-12-24",
        "updated": "2026-12-24",
        "category": "Market Movement",
        "body": """
            <p>
              Every dynasty roster eventually holds the same uncomfortable asset: a
              veteran who is still producing, still starting for you every week, and
              quietly becoming unsellable. The mistake is rarely holding him too
              early. It is holding him one season too long, because the season where
              his production finally falls is the same season his trade value falls
              through the floor, and by then the offers have already stopped coming.
              Selling aging veterans well is a timing skill, and the timing is set by
              the market, not by the player.
            </p>
            <h2 class="static-section-title">The cliff is a market event first</h2>
            <p>
              Prices fall before production does. A running back at 27 with a full
              workload still scores like a starter, but every manager in your league
              has seen the aging curve, and nobody pays a young player's price for a
              season they expect to be his last big one. That is why the return on a
              veteran shrinks gradually and then suddenly: first the offers lose the
              extra pick, then they lose the young player, then they stop. The
              production cliff, when it comes, only confirms what the market already
              charged you for. Read the
              <a href="/guides/positional-aging-curves">positional aging curves</a>
              for where each position's price typically starts to bend.
            </p>
            <p>
              The practical tell is not age alone. It is age plus any softening in the
              role: a few snaps a game drifting to a younger teammate, the goal line
              work getting shared, the targets arriving a little later in the
              progression. A veteran holding his full role at 28 is a different asset
              from the same player at 28 losing the edges of his job, and the second
              one needs to be sold while his box scores still argue for him.
            </p>
            <h2 class="static-section-title">The sell window opens earlier than you think</h2>
            <p>
              The best time to sell a veteran is the moment your team stops being a
              real contender with him. A fringe playoff team holding a 29-year-old
              starter is paying contender prices for a roster that cannot cash them
              in. Sell into the playoff race instead: the teams actually chasing a
              title will pay for points this December in a way they never will in
              February, because in December the points are real and the alternative
              is losing. In-season, to a contender, at full price is the whole
              strategy. Every month after that, the same player is a depreciating
              asset being marketed to fewer buyers.
            </p>
            <p>
              If you miss the in-season window, the opening of the offseason is the
              second chance: playoff production is fresh, and at least one manager
              who fell short will want to buy the season he just watched. What you
              should not do is carry the veteran through an entire offseason hoping
              his price recovers. Prices for aging players almost never recover. They
              pause, and then they fall again.
            </p>
            <h2 class="static-section-title">What to ask for in return</h2>
            <p>
              Ask for time, not points. The return for an aging starter should be
              some mix of draft picks and younger players whose values are still
              rising, because you are trading the last of his window for the start of
              someone else's. A first-round pick is the cleanest return. A younger
              player a tier below with a growing role is often the better one,
              because picks still have to survive your own drafting. What you should
              avoid is the lateral return: another veteran of similar age coming back
              the other way. That trade changes the name on the problem without
              solving it, and both rosters get older for nothing.
            </p>
            <p>
              Price the deal with the
              <a href="/dynasty-trade-value-chart">trade value chart</a> open, and
              expect to give a small discount off the sticker price. The chart says
              what the veteran is worth today. The market pays for what he will be
              worth next year, and the gap between those two numbers is the cost of
              being the seller who waited. Taking slightly less than full value in
              November is not losing the trade. It is how you avoid getting nothing
              in June.
            </p>
            <h2 class="static-section-title">When to hold the veteran instead</h2>
            <p>
              Selling is not a religion. If you are a genuine contender, an aging
              starter's points this season can be worth more than any realistic
              return, because titles are the point of the exercise and a pick does
              not start in your semifinal. Hold him, ride the season, and accept that
              his value may end with your run. The same logic covers the veteran
              whose market has already collapsed: if the best offer is a late pick
              and a prayer, the points he scores for a rebuilding team's lineup, and
              the floor he gives your younger players' development window, can be
              worth more than the prayer.
            </p>
            <p>
              The line is honesty about your window. Contenders hold veterans.
              Everyone else sells them, earlier than feels comfortable, to the teams
              still chasing this season. The managers who lose value are the ones in
              the middle who call themselves contenders in October and rebuilders in
              January, and end up selling at January prices the player they could
              have sold at October prices.
            </p>
            <h2 class="static-section-title">How the conversation usually goes wrong</h2>
            <p>
              Most veteran sales die in the negotiation, not the valuation. The seller
              opens with the season the player just had, the buyer answers with the
              season he is afraid of, and both are describing the same player
              honestly. Close the gap by selling the role instead of the age: the
              touches, the red zone work, and the weekly floor the buyer is actually
              acquiring for his playoff run. Offers framed on the next eight weeks
              get accepted. Offers framed on the last three seasons get argued with,
              because the buyer is not purchasing the last three seasons. And send
              the offer to more than one contender. A veteran with two bidders is a
              market. A veteran with one bidder is a favor you are asking for.
            </p>
            <div class="highlight-box">
              Bottom line: a veteran's price falls before his production does. Sell
              him to a contender while he is still scoring, ask for picks and rising
              players, and only hold him if your own title window is real.
            </div>
        """,
    },
    "rookie-pick-values-offseason": {
        "title": "How Rookie Pick Values Move Through the Offseason",
        "summary": "A rookie pick is a range of outcomes, and the market prices that range differently every month. When picks are cheap, when they peak, and what they become on draft day.",
        "published": "2026-12-24",
        "updated": "2026-12-24",
        "category": "Market Movement",
        "body": """
            <p>
              A rookie draft pick is the strangest asset in dynasty. It has no stats,
              no injury risk, and no bad games, and yet its price moves more over an
              offseason than almost any player's. That is because a pick is not a
              player. It is a range of possible players, and the market prices the
              range, widening and narrowing it as information arrives. Understanding
              that rhythm tells you when to buy picks, when to sell them, and why the
              same pick can be a bargain in January and a trap in April.
            </p>
            <h2 class="static-section-title">Winter: picks are quiet and usually cheap</h2>
            <p>
              In the first weeks after a season ends, picks trade at their softest
              prices of the year. The class has no faces yet, the draft feels far
              away, and managers are pricing this year's production because it is the
              last thing they watched. A future first changes hands in this window as
              a throw-in to balance a veteran deal more often than it should, because
              nobody has done the work on what the pick actually buys. If your team
              is rebuilding, winter is when you collect picks: attach them to every
              veteran sale, and prefer them over the marginal young player in a deal,
              because the pick cannot lose value to an injury or a depth chart in
              February.
            </p>
            <p>
              The exception is the very top of a strong class. Once a prospect at the
              top separates himself, the first one or two picks start pricing like
              the player himself, and the discount for uncertainty mostly disappears.
              The value in winter is in the middle of the first round and the seconds
              nobody has bothered to project yet.
            </p>
            <h2 class="static-section-title">Spring: information reprices every slot</h2>
            <p>
              The combine, pro days, and free agency each move pick values, because
              each one narrows the range. Testing confirms or questions the athletes
              at the top of the class. Free agency opens and closes landing spots: a
              team that signs a veteran starter no longer needs the rookie at that
              position, and the pick that was going to buy him slides to a different
              name. As the likely contents of each slot get clearer, the slots
              holding the popular names rise and the ones after the tier break fall,
              sometimes hard. This is the window where the difference between an
              early first and a late first stops being a guess and becomes the real
              shape of the class.
            </p>
            <p>
              Watch the tier breaks, not the order. A class usually has a group of
              prospects the market treats as near-equals, then a cliff. The last pick
              inside the tier is worth nearly as much as the first one, and the first
              pick after the cliff is worth much less than the pick in front of it.
              Trading down inside a tier is free value. Trading down across the cliff
              is selling the asset and keeping the receipt.
            </p>
            <h2 class="static-section-title">Draft week: the peak, and the drop after</h2>
            <p>
              Picks reach their highest prices in the days around the NFL Draft, and
              peak again during your own rookie draft, when every manager can see the
              exact name a pick is about to become. Hope is the most expensive
              emotion in the format, and an unspent pick is pure hope: it cannot
              disappoint until it is spent. That is why the richest sell window of
              the year is offering your pick while it is on the clock to a manager
              who has fallen for the player still on the board.
            </p>
            <p>
              The drop after the pick is spent is just as reliable. The drafted
              player now has a team, a depth chart, and a path that can be doubted,
              and his price settles to what the market thinks of the actual outcome
              instead of the best one. Some picks beat the drop, the ones that land
              a falling prospect in a clean role. Most do not. If you intend to
              convert picks into proven production, sell them at the peak rather
              than drafting and hoping to sell the player for the same price in May.
              The math is in the
              <a href="/guides/dynasty-trade-value">trade value guide</a>: the pick
              and the player sit on the same scale, and the pick is usually the side
              priced on optimism.
            </p>
            <h2 class="static-section-title">What actually sets a pick's price</h2>
            <p>
              Four things: the strength of the class at that slot, the pick's
              position inside its tier, how far away the draft is, and your league's
              own habits. A future first from a strong team is a late pick in
              disguise, and a future first from a rebuilding team can be the best
              asset in a deal, so price the team, not just the year. In Superflex,
              early picks carry a premium that 1QB picks never will, because the top
              of the class holds quarterbacks. And every league has managers who
              overpay for picks and managers who give them away. Knowing which is
              which is worth more than any chart, though the
              <a href="/dynasty-trade-value-chart">value chart</a> is where you check
              your price before you send the offer.
            </p>
            <h2 class="static-section-title">Trading picks without a draft in sight</h2>
            <p>
              Future picks, the ones a year or more out, trade at a standing discount
              because they are the easiest asset to be patient about and the hardest
              to picture. That discount is the rebuilding manager's friend: a future
              first accepted today as a balancing piece in a veteran deal is often
              the most valuable thing in the trade by the time it comes due,
              especially when it belongs to a team whose own window is closing. The
              risk runs the other way for contenders. Spending a future first on a
              rental is borrowing from a roster you have not met yet, and the bill
              arrives in the season where your core is a year older. Spend future
              picks on players who will still be starters when the pick would have
              been spent, and the calendar stops being your creditor.
            </p>
            <div class="highlight-box">
              Bottom line: buy picks in the quiet winter, let spring information
              sort the tiers, and sell at the draft-week peak, when an unspent pick
              is priced on hope instead of on a player.
            </div>
        """,
    },

}

GUIDE_ORDER = [
    "dynasty-trade-value",
    "superflex-vs-1qb",
    "reading-advanced-metrics",
    "rookie-draft-strategy",
    "buy-low-sell-high",
    "evaluating-a-trade",
    "two-for-one-consolidation-trade-case",
    "dynasty-rebuild-strategy",
    "contending-in-dynasty",
    "te-premium-leagues",
    "startup-draft-guide",
    "waiver-wire-and-faab",
    "adp-vs-trade-value",
    "positional-aging-curves",
    "using-the-trade-calculator",
    "fantasy-playoff-checklist",
    "streaming-defenses-and-kickers",
    "panic-meter-when-to-worry",
    "usage-over-box-score",
    "panic-meter-week-9",
    "dynasty-outlook-washington-burden-golden",
    "dynasty-outlook-olave-flowers-mcmillan",
    "dynasty-outlook-chase-st-brown-lamb",
    "dynasty-outlook-burden-tate-golden",
    "trade-windows-week-7",
    "carnell-tate-trade-polls",
    "dynasty-offseason-calendar",
    "selling-aging-veterans",
    "rookie-pick-values-offseason",
]


# End-of-article CTA pairing: the one live tool or board each guide
# points its readers at, rendered by the shared article template in
# routes/public_bp.py. Defined once here, with the guide metadata, so
# no template hardcodes a per-article link. A guide missing from the
# map falls back to the trade calculator.
GUIDE_TOOL_LINKS = {
    "dynasty-trade-value": ("/dynasty-trade-value-chart", "dynasty trade value chart"),
    "superflex-vs-1qb": ("/dynasty-trade-value-chart", "dynasty trade value chart"),
    "reading-advanced-metrics": ("/metrics", "advanced metrics board"),
    "rookie-draft-strategy": ("/prospects", "prospect rankings"),
    "buy-low-sell-high": ("/trade", "trade calculator"),
    "evaluating-a-trade": ("/trade", "trade calculator"),
    "two-for-one-consolidation-trade-case": ("/trade", "trade calculator"),
    "dynasty-rebuild-strategy": ("/rankings/dynasty", "dynasty rankings"),
    "contending-in-dynasty": ("/rankings/dynasty", "dynasty rankings"),
    "te-premium-leagues": ("/rankings/dynasty", "dynasty rankings"),
    "startup-draft-guide": ("/rankings/dynasty", "dynasty rankings"),
    "waiver-wire-and-faab": ("/rankings/rest-of-season", "rest-of-season rankings"),
    "adp-vs-trade-value": ("/dynasty-trade-value-chart", "dynasty trade value chart"),
    "positional-aging-curves": ("/rankings/dynasty", "dynasty rankings"),
    "using-the-trade-calculator": ("/trade", "trade calculator"),
    "fantasy-playoff-checklist": ("/rankings/rest-of-season", "rest-of-season rankings"),
    "streaming-defenses-and-kickers": ("/rankings/rest-of-season", "rest-of-season rankings"),
    "panic-meter-when-to-worry": ("/rankings/rest-of-season", "rest-of-season rankings"),
    "usage-over-box-score": ("/metrics", "advanced metrics board"),
    "panic-meter-week-9": ("/rankings/rest-of-season", "rest-of-season rankings"),
    "dynasty-outlook-washington-burden-golden": ("/dynasty-trade-value-chart", "dynasty trade value chart"),
    "dynasty-outlook-olave-flowers-mcmillan": ("/dynasty-trade-value-chart", "dynasty trade value chart"),
    "dynasty-outlook-chase-st-brown-lamb": ("/dynasty-trade-value-chart", "dynasty trade value chart"),
    "dynasty-outlook-burden-tate-golden": ("/dynasty-trade-value-chart", "dynasty trade value chart"),
    "trade-windows-week-7": ("/trade", "trade calculator"),
    "carnell-tate-trade-polls": ("/trade", "trade calculator"),
    "dynasty-offseason-calendar": ("/rankings/dynasty", "dynasty rankings"),
    "selling-aging-veterans": ("/dynasty-trade-value-chart", "dynasty trade value chart"),
    "rookie-pick-values-offseason": ("/dynasty-trade-value-chart", "dynasty trade value chart"),
}

_DEFAULT_GUIDE_TOOL = ("/trade", "trade calculator")


def guide_tool_link(slug: str) -> tuple:
    """(href, label) of the live tool/board a guide's closing CTA
    points at; the trade calculator is the default pairing."""
    return GUIDE_TOOL_LINKS.get(slug, _DEFAULT_GUIDE_TOOL)


# ── Read time + section helpers ─────────────────────────────────────────────
# Pure functions over a guide's body HTML, shared by the index cards, the
# article header, and the tests so every surface agrees on the numbers.

import html as _html_module
import re as _re

_H2_RE = _re.compile(r'<h2 class="static-section-title">(.*?)</h2>', _re.DOTALL)
_TAG_RE = _re.compile(r"<[^>]+>")


def guide_word_count(body: str) -> int:
    """Words in a guide body, markup stripped."""
    text = _html_module.unescape(_TAG_RE.sub(" ", body or ""))
    return len(text.split())


def guide_read_minutes(body: str) -> int:
    """Read time in minutes at READ_TIME_WPM, minimum 1."""
    return max(1, int(guide_word_count(body) / READ_TIME_WPM + 0.5))


def _guide_anchor(title: str, seen: dict) -> str:
    base = _re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-") or "section"
    count = seen.get(base, 0) + 1
    seen[base] = count
    return base if count == 1 else f"{base}-{count}"


def guide_sections(body: str) -> list:
    """[(anchor, title)] for the body's h2 sections, in document order.

    Anchors come from the same pass guide_body_with_section_ids uses, so
    a jump pill's href always matches the id stamped on its heading.
    """
    seen: dict = {}
    sections = []
    for match in _H2_RE.finditer(body or ""):
        title = _html_module.unescape(_TAG_RE.sub(" ", match.group(1)))
        title = " ".join(title.split())
        sections.append((_guide_anchor(title, seen), title))
    return sections


def guide_body_with_section_ids(body: str) -> tuple:
    """(body_html, sections) with an id stamped on every h2 section.

    The stored body copy is untouched; ids are added at render time only
    so the article header's chapter list has targets.
    """
    sections = guide_sections(body)
    if not sections:
        return body, sections
    anchors = iter(anchor for anchor, _title in sections)

    def _stamp(_match) -> str:
        return (
            f'<h2 class="static-section-title" id="guide-sec-{next(anchors)}">'
            f"{_match.group(1)}</h2>"
        )

    return _H2_RE.sub(_stamp, body), sections
