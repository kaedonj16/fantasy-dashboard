"""ScoreZone clip matcher: official X clips for stored highlight plays.

Pipeline (runs inside the scorezone-store poll, see ``poll_once``):

1. Wanted list: plays already in the play store (``redzone_plays``) that
   carry an ESPN ``wallclock`` and have no clip yet. TDs, 40+ yard gains
   and turnovers are the highlight kinds; every other play is wanted as
   an ordinary play, because Moments surfaces any play with a video.
   Highlight kinds keep match priority (see step 3).
2. Fetch: recent tweets from @NFL plus the two team accounts of each game
   with an open wanted play, via the X API v2 user-tweets endpoint with
   ``since_id`` incremental reads (smallest reads possible; X reads are
   pay-per-use and were authorized for this job only).
3. Gate (precision over coverage): a tweet becomes a play's clip only when
   the author is @NFL or one of the game's team accounts, the tweet was
   posted within [play wallclock, +20 minutes], the caption names the
   playmaker's surname (or the passer's surname: @NFL's house style is
   "BURROW. JA'MARR. TOUCHDOWN.", passer + first name only), the
   caption actually describes the play or the score
   (a play signal: touchdown / end zone / a yardage line / "extends the
   lead" / "intercepted" etc. -- a surname-only caption matched a post-TD
   fan moment on 2026-11-08), the caption is not a multi-play roundup, the
   tweet actually carries video media (a photo / GIF / text-only post is
   not a clip, however well its caption fits -- photo posts sailed
   through the old gate because only square VIDEO graphics were flagged,
   and stored as forever-"processing" Watch buttons), and
   exactly one wanted play in the whole slate fits. Anything ambiguous
   stores nothing, so a Watch button can never point at the wrong play.
   Candidates are tiered: highlight plays (TD / turnover / big gain) are
   considered first, and an ordinary play is consulted only when no
   highlight play fits the caption, so the wider wanted list can never
   change a highlight match. Two guards keep a touchdown clip from
   landing on a neighbouring non-TD play (DET vs TEN, 2026-12-13: St.
   Brown's 16-yard catch 18 game-clock seconds before his 3-yard TD
   claimed the second official account's copy of the TD clip): a
   caption carrying a touchdown-only signal can only ever be claimed
   by a TD play, and a highlight play that is already clipped -- in an
   earlier pass (passed in as a blocker) or earlier in this same pass
   -- still blocks a tweet that fits it from downgrading to an
   ordinary play, because @NFL and the team account routinely post
   the same TD video as two different tweets.
4. Store: ``redzone_play_clips`` via utils.scorezone_store; the feed and
   moments payloads stamp the clip onto the play at read time.

Credentials: the poller runs server-side on Render with no access to the
custom.x connector's OAuth store, so fetches use an app bearer token from
the ``X_BEARER_TOKEN`` environment variable (set it on the
scorezone-store-poll cron). With no token the pass is a silent no-op.
The same endpoint shape is available locally through the connector helper
(``x_api.py tweets --username NFL``) for manual checks.
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
import unicodedata
import urllib.parse
import urllib.request
from datetime import datetime, timezone

logger = logging.getLogger(__name__)

_X_API = "https://api.x.com/2"
NFL_HANDLE = "NFL"

# Official team accounts, keyed by the repo's canonical team abbreviation
# (utils.nfl.canon_team output). Curated: these are the accounts whose TD
# clip posts the backtest actually surfaced (@NFL carried every match, team
# accounts are the second source).
TEAM_X_HANDLES = {
    "ARI": "AZCardinals", "ATL": "AtlantaFalcons", "BAL": "Ravens",
    "BUF": "BuffaloBills", "CAR": "Panthers", "CHI": "ChicagoBears",
    "CIN": "Bengals", "CLE": "Browns", "DAL": "dallascowboys",
    "DEN": "Broncos", "DET": "Lions", "GB": "packers",
    "HOU": "HoustonTexans", "IND": "Colts", "JAX": "Jaguars",
    "KC": "Chiefs", "LAC": "Chargers", "LAR": "RamsNFL", "LV": "Raiders",
    "MIA": "MiamiDolphins", "MIN": "Vikings", "NE": "Patriots",
    "NO": "Saints", "NYG": "Giants", "NYJ": "nyjets", "PHI": "Eagles",
    "PIT": "steelers", "SEA": "Seahawks", "SF": "49ers",
    "TB": "Buccaneers", "TEN": "Titans", "WAS": "Commanders",
}

_WINDOW_S = 20 * 60          # tweet must land within 20 min of the play
                             # (was 12: team accounts regularly post the
                             # clip 13-19 min after the play, and those
                             # plays missed forever -- Colts@Texans,
                             # 2026-11-19, 1 of 3 TDs matched)
_FETCH_GRACE_S = 5 * 60      # keep polling a play a bit past its window
_RESCAN_AFTER_S = 5 * 60     # an unmatched play this old gets one
                             # time-window re-read (see maybe_run_clip_pass)
_FILL_WINDOW_S = 48 * 3600   # a matched clip stays fill-eligible 48h: X's
                             # media transcoding has been observed lagging
                             # the post by 30+ min, far past the match
                             # window, and a media-less clip otherwise
                             # never gains its video outside a backfill
_THROTTLE_S = 50.0           # min seconds between passes per process
_STATE_KEY = "scorezone_clips_x_state"

_ROUNDUP_RE = re.compile(r"highlights|best plays|every touchdown", re.IGNORECASE)

# A clip caption must describe the play or the score, not merely name the
# scorer. Surname + account + window alone matched @NFL's post-TD fan
# moment for Tee Higgins' TD (2026-11-08, tweet 2119454853554418046:
# "Tee Higgins just made this @Bengals fan's day" -- landscape video of
# him handing the ball to a fan, posted inside the window). The phrases
# below cover every verified backtest caption, including the ones with no
# TD keyword ("adds six more to the board", "extends the lead",
# "on his way to the end zone"), plus the standard play-by-play caption
# shapes (yardage lines, "finds X for...", "takes it to the house") and
# the terse team-account shape "THE CATCH. THE SCORE." (Chiefs,
# 2026-11-08), which is why the bare noun "score" counts as a signal.
# Big-gain and turnover shapes ("for 47 yards", "huge gain",
# "intercepted", "fumbles") joined when the wanted list widened past
# TDs; they describe the play the same way, and every other gate
# (official account, window, exactly one play) still applies.
# The bare word "six" and "jump ball" joined 2026-11-19: @NFL's TNF
# captions for two of the night's three Texans TDs were pure hype with
# no TD vocabulary at all ("STROUD. NICO. SIX." for Collins, "BOUTTE
# JUMP BALL. ANOTHER ONE FOR STROUD." for Boutte, both ~100s after the
# plays) and the signal gate killed both. A bare "six" is safe inside
# this gate stack: the caption must still name the scorer (or passer),
# come from an official account inside the window, and fit exactly one
# play -- the Higgins fan post that motivated the gate has no "six".
_PLAY_SIGNAL_RE = re.compile(
    r"touchdowns?\b"
    r"|\btd\b"
    r"|end ?zone"
    r"|for (6|six)\b"
    r"|adds six\b"
    r"|six more\b"
    r"|\bsix\b"
    r"|jump ball\b"
    r"|on the board\b"
    r"|extends the lead\b"
    r"|pick[ -]?six\b"
    r"|scoop and score\b"
    r"|house call\b"
    r"|to the house\b"
    r"|paydirt\b"
    r"|walks? it in\b"
    r"|takes it in\b"
    r"|(runs?|rushes|dives) it in\b"
    r"|in for the score\b"
    r"|\bscored\b|\bscores\b|\bscore\b"
    r"|connects with\b"
    r"|floats it\b"
    r"|finds .{1,40}? for\b"
    r"|intercept\w*"
    r"|picked off\b"
    r"|picks off\b"
    r"|\bint\b"
    r"|\bfumble[ds]?\b|\bfumbling\b"
    r"|huge gain\b"
    r"|big gain\b"
    r"|explosive\b"
    r"|deep (ball|shot|strike)\b"
    r"|\d{1,3}[- ](yds?|yards?)\b",
    re.IGNORECASE,
)
# The "Name to Name" completion shorthand ("Baker to Egbuka") is a play
# description in its own right: @NFL's clip for Emeka Egbuka's TD on
# 2026-11-30 was captioned "Baker to Egbuka at the end of the first
# half!" -- scorer surname, official account, 51s after the play,
# landscape video -- and carried NO other signal vocabulary, so the
# signal gate killed the night's only landscape clip for that TD.
# Case-sensitive on purpose (the main signal regex is case-insensitive):
# both names must be capitalised, or all-caps, so prose like "on his
# way to the end zone" or "road to the playoffs" cannot trip it.
_NAME_TO_NAME_RE = re.compile(
    r"[A-Z][a-z]+ to [A-Z][a-z]+|[A-Z]{2,} TO [A-Z]{2,}")

_SUFFIX_TOKENS = {"jr", "sr", "ii", "iii", "iv", "v"}
_TD_STAT_KEYS = ("rec_td", "rush_td", "def_td")

_last_pass_ts = 0.0


# ---------------------------------------------------------------------------
# Names / captions
# ---------------------------------------------------------------------------

def _norm_tokens(text: str) -> list[str]:
    """Lowercase word tokens, accents folded, punctuation as separators."""
    s = unicodedata.normalize("NFKD", str(text or ""))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.findall(r"[a-z0-9]+", s.lower())


def surname_of(full_name: str) -> str:
    """Normalized surname token for a player name (suffixes stripped)."""
    tokens = _norm_tokens(full_name)
    while tokens and tokens[-1] in _SUFFIX_TOKENS:
        tokens.pop()
    return tokens[-1] if tokens else ""


def first_name_of(full_name: str) -> str:
    """Normalized first-name token, or "" when too short to be evidence.

    Team accounts often caption a TD with the scorer's first name alone
    (@Buccaneers on Egbuka's 2026-11-30 TD: "Emeka finishes the drive
    for 6!"). A first name is weaker evidence than a surname, so the
    matcher consults it only as a last tier, and only at 4+ chars:
    short names ("Tee", "Ja") and collisions are left unmatched, and
    the exactly-one-play gate still decides.
    """
    tokens = _norm_tokens(full_name)
    if not tokens:
        return ""
    first = tokens[0]
    return first if len(first) >= 4 else ""


_HANDLE_RE = re.compile(r"@([A-Za-z0-9_]+)")
_HANDLE_PART_RE = re.compile(r"[A-Z]+(?![a-z])|[A-Z][a-z]+|[a-z]+")


def _caption_tokens(text: str) -> set:
    """Caption tokens for surname matching, mentions included.

    Team accounts increasingly name players ONLY by @-mention, and the
    plain token split mangles those handles past recognition:
    "@Kenneth_Walker9" tokenizes to {"kenneth", "walker9"} and
    "@PatrickMahomes" to {"patrickmahomes"}, so the scorer's surname
    never appears and a real TD clip is missed (Chiefs, 2026-11-08:
    "THE CATCH. THE SCORE. @PatrickMahomes x @Kenneth_Walker9", posted
    83 seconds after Kenneth Walker III's TD, matched nothing). Split
    each handle on underscores, camelCase and digit runs, and also add
    every token's trailing-digit-stripped form, so the surname survives.
    """
    tokens = set(_norm_tokens(text))
    for handle in _HANDLE_RE.findall(str(text or "")):
        for part in handle.split("_"):
            for piece in _HANDLE_PART_RE.findall(part):
                tokens.add(piece.lower())
    for tok in list(tokens):
        stripped = tok.rstrip("0123456789")
        if stripped and stripped != tok:
            tokens.add(stripped)
    return tokens


def _surname_in_tokens(surname: str, tokens: set) -> bool:
    """True when a caption token carries this surname.

    Exact token, or a fused token that ENDS with the surname:
    "@teehiggins5" tokenizes to "teehiggins", which no underscore or
    camelCase split can open, but it still ends with "higgins". The
    suffix rule requires a surname of 4+ chars so short names cannot
    false-positive on unrelated words.
    """
    if not surname:
        return False
    if surname in tokens:
        return True
    if len(surname) < 4:
        return False
    return any(
        len(t) > len(surname) and t.endswith(surname) for t in tokens)


def _any_surname_in_tokens(surnames, tokens: set) -> bool:
    return any(_surname_in_tokens(sn, tokens) for sn in surnames or ())


def is_roundup_caption(text: str) -> bool:
    return bool(_ROUNDUP_RE.search(str(text or "")))


def has_play_signal(text: str) -> bool:
    """True when a caption describes the play or the score itself.

    Naming the scorer is not enough: celebration, fan-moment, injury and
    interview posts all name him too, and they post inside the same
    match window with landscape video.
    """
    text = str(text or "")
    return bool(
        _PLAY_SIGNAL_RE.search(text) or _NAME_TO_NAME_RE.search(text))


# The touchdown-only subset of the play signals above: phrases that
# describe a play ENDING in a touchdown, as opposed to signals any big
# or ordinary play can carry (a yardage line, "huge gain", "connects
# with", "finds X for...", name-to-name, an interception, a fumble).
# A caption carrying one of these can only be a TD play's clip, so no
# non-TD play -- ordinary, big gain or turnover -- may claim it. This
# is the guard that stops the second official account's copy of a TD
# clip from landing on the same receiver's routine catch seconds
# earlier (DET vs TEN, 2026-12-13). "Jump ball" is deliberately NOT
# here: it describes the catch, not the score, and ordinary jump-ball
# catches exist. Bare "six" IS here: inside this gate stack it has
# only ever appeared in TD captions ("STROUD. NICO. SIX."), and a
# yardage line writes its number as digits, never the word.
_TD_SIGNAL_RE = re.compile(
    r"touchdowns?\b"
    r"|\btd\b"
    r"|end ?zone"
    r"|for (6|six)\b"
    r"|adds six\b"
    r"|six more\b"
    r"|\bsix\b"
    r"|on the board\b"
    r"|extends the lead\b"
    r"|pick[ -]?six\b"
    r"|scoop and score\b"
    r"|house call\b"
    r"|to the house\b"
    r"|paydirt\b"
    r"|walks? it in\b"
    r"|takes it in\b"
    r"|(runs?|rushes|dives) it in\b"
    r"|in for the score\b"
    r"|\bscored\b|\bscores\b|\bscore\b",
    re.IGNORECASE,
)


def has_td_signal(text: str) -> bool:
    """True when a caption describes a touchdown specifically.

    Such a caption can only belong to a TD play: match_tweets refuses
    to let any non-TD play claim it, however well the surname and
    window fit.
    """
    return bool(_TD_SIGNAL_RE.search(str(text or "")))


# ---------------------------------------------------------------------------
# Wanted list
# ---------------------------------------------------------------------------

_BIG_GAIN_YDS = 40.0


def _row_yards(stat: dict) -> float:
    """Play yards credited on one stat line (max of pass/rush/rec)."""
    try:
        return max(
            float(stat.get("pass_yds") or 0),
            float(stat.get("rush_yds") or 0),
            float(stat.get("rec_yds") or 0),
        )
    except (TypeError, ValueError):
        return 0.0


def _is_turnover_row(stat: dict) -> bool:
    try:
        return (
            float(stat.get("int") or 0) > 0
            or float(stat.get("def_int") or 0) > 0
            or float(stat.get("fum_lost") or 0) > 0
            or float(stat.get("fum_rec") or 0) > 0
        )
    except (TypeError, ValueError):
        return False


def build_wanted_plays(
    game_id: str,
    rows: list[dict],
    pid_to_name: dict,
    *,
    def_pids=frozenset(),
    away: str = "",
    home: str = "",
) -> list[dict]:
    """Wanted plays for one game from stored play rows.

    A play is wanted when some row carries an ESPN wallclock (the window
    anchor). The highlight kinds classify as before -- a TD
    (``kind="td"``), a 40+ yard gain (``"big_gain"``), or a turnover
    (``"turnover"``; a play that is both a big gain and a turnover is a
    turnover, mirroring the Moments priority td > turnover > big_gain)
    -- and every other play is wanted as ``kind="play"``: Moments takes
    any play with a video (Kaedon, 2026-11-30), so an ordinary play a
    clip names must be matchable too. ``match_tweets`` consults the
    highlight kinds first, so a ``"play"`` entry can only claim a tweet
    no highlight play fits.

    Scorers are the featured playmakers: for a TD, the players credited
    with it in their stat line (rec/rush/def); for a big gain, the
    receiver or rusher who gained the yards; for a turnover, both sides
    of the takeaway: the QB who threw the interception or the carrier
    who lost the fumble, and the individual defender credited with the
    pick or recovery (def_int / fum_rec rows; team DEF pids are excluded
    as always). When attribution credits nobody,
    every involved non-DEF player is a candidate. Passers are recorded
    separately: they never become the play's scorer, but their surname is
    an accepted matching name, because official captions routinely name
    the passer and only the playmaker's first name ("Burrow finds Tee in
    the end zone"). Plays with no resolvable playmaker name are dropped:
    an unnameable play can never be matched precisely.
    """
    from utils.nfl import canon_team
    from utils.scorezone import _iso_to_epoch

    by_play: dict[str, list[dict]] = {}
    for row in rows or []:
        if isinstance(row, dict) and row.get("play_id"):
            by_play.setdefault(str(row["play_id"]), []).append(row)

    accounts = {NFL_HANDLE}
    for team in (away, home):
        handle = TEAM_X_HANDLES.get(canon_team(team) or "")
        if handle:
            accounts.add(handle)

    wanted: list[dict] = []
    for play_id, group in by_play.items():
        wallclock = 0
        for r in group:
            if r.get("wallclock"):
                wallclock = _iso_to_epoch(str(r["wallclock"]))
                if wallclock:
                    break
        if not wallclock:
            continue
        td_rows = [r for r in group if r.get("is_td")]
        if td_rows:
            kind = "td"
            credit_rows = td_rows
        else:
            # Turnover is stat-only, like the Moments API: a raw text
            # match classifies own-team fumble recoveries and fumbles
            # out of bounds as turnovers, and an "intercepted" booth line
            # marks every row of the play. With no turnover stat on any
            # row the play falls through to big_gain / ordinary play,
            # where a clip can still match it at the lower tier.
            is_turnover = any(
                _is_turnover_row(r.get("stat_line") or {}) for r in group
            )
            is_big_gain = any(
                _row_yards(r.get("stat_line") or {}) >= _BIG_GAIN_YDS
                for r in group
            ) or any(
                # Return yardage qualifies on the same basis as
                # scrimmage yardage: a 40+ yard punt / kickoff return
                # is a big play even though the stat model carries no
                # return stat line.
                isinstance((r.get("kick") or {}).get("return_yards"), (int, float))
                and not isinstance((r.get("kick") or {}).get("return_yards"), bool)
                and float((r.get("kick") or {}).get("return_yards")) >= _BIG_GAIN_YDS
                for r in group
            )
            if is_turnover:
                kind = "turnover"
            elif is_big_gain:
                kind = "big_gain"
            else:
                # Ordinary play: still wanted (Kaedon, 2026-11-30: any
                # play with a video belongs in Moments, so any play a
                # clip can name must be matchable). match_tweets keeps
                # these in a lower tier so they can never block or steal
                # a TD / turnover / big-gain match.
                kind = "play"
            credit_rows = group
        scorer_pids: list[str] = []
        passer_pids: list[str] = []
        involved_pids: list[str] = []
        for r in credit_rows:
            pid = str(r.get("pid") or "")
            if not pid or pid in def_pids:
                continue
            involved_pids.append(pid)
            stat = r.get("stat_line") or {}
            try:
                if kind == "td":
                    if any(float(stat.get(k) or 0) > 0 for k in _TD_STAT_KEYS):
                        scorer_pids.append(pid)
                    if float(stat.get("pass_td") or 0) > 0:
                        passer_pids.append(pid)
                elif kind == "big_gain":
                    if (
                        float(stat.get("rec_yds") or 0) >= _BIG_GAIN_YDS
                        or float(stat.get("rush_yds") or 0) >= _BIG_GAIN_YDS
                    ):
                        scorer_pids.append(pid)
                    if float(stat.get("pass_yds") or 0) >= _BIG_GAIN_YDS:
                        passer_pids.append(pid)
                elif kind == "play":
                    # Ordinary play: whoever gained the yards is the
                    # featured name (any positive rec/rush line); the
                    # passer is recorded separately, exactly as for a
                    # big gain without the yardage bar.
                    if (
                        float(stat.get("rec_yds") or 0) > 0
                        or float(stat.get("rush_yds") or 0) > 0
                    ):
                        scorer_pids.append(pid)
                    if float(stat.get("pass_yds") or 0) > 0:
                        passer_pids.append(pid)
                else:  # turnover
                    # Both sides of the takeaway are featured names:
                    # official captions name the QB who threw the pick /
                    # the carrier who lost the fumble AND, just as often,
                    # the defender who took it (def_int / fum_rec rows are
                    # individual defenders, not DEF pids). All are scorer
                    # tier for this one play; the exactly-one-candidate
                    # gate still decides.
                    if (
                        float(stat.get("int") or 0) > 0
                        or float(stat.get("fum_lost") or 0) > 0
                        or float(stat.get("def_int") or 0) > 0
                        or float(stat.get("fum_rec") or 0) > 0
                    ):
                        scorer_pids.append(pid)
                    if float(stat.get("pass_yds") or 0) > 0:
                        passer_pids.append(pid)
            except (TypeError, ValueError):
                continue
        if kind == "big_gain":
            # The play-level kick row carries no pid, so the loop above
            # never sees it: the returner of a 40+ yard return is the
            # play's scorer for matching purposes.
            for r in credit_rows:
                kick = r.get("kick") or {}
                ret_pid = str(kick.get("returner_pid") or "")
                ry = kick.get("return_yards")
                if (
                    ret_pid and ret_pid not in def_pids
                    and isinstance(ry, (int, float))
                    and not isinstance(ry, bool)
                    and float(ry) >= _BIG_GAIN_YDS
                    and ret_pid not in scorer_pids
                ):
                    scorer_pids.append(ret_pid)
        scorers: list[str] = []
        for pid in (scorer_pids or involved_pids):
            name = str((pid_to_name or {}).get(pid) or "")
            if name and surname_of(name):
                scorers.append(name)
        if not scorers:
            continue
        passers: list[str] = []
        for pid in passer_pids:
            name = str((pid_to_name or {}).get(pid) or "")
            if name and surname_of(name) and name not in scorers:
                passers.append(name)
        first = credit_rows[0]
        wanted.append({
            "game_id": str(game_id),
            "play_id": play_id,
            "kind": kind,
            "wallclock": wallclock,
            "quarter": first.get("quarter") or "",
            "clock": first.get("clock") or "",
            "scorers": scorers,
            "scorer_surnames": {surname_of(n) for n in scorers},
            "scorer_first_names": {
                fn for n in scorers if (fn := first_name_of(n))},
            "passers": passers,
            "passer_surnames": {surname_of(n) for n in passers},
            "name_surnames": (
                {surname_of(n) for n in scorers}
                | {surname_of(n) for n in passers}
            ),
            "accounts": accounts,
        })
    return wanted


def build_wanted_td_plays(
    game_id: str,
    rows: list[dict],
    pid_to_name: dict,
    *,
    def_pids=frozenset(),
    away: str = "",
    home: str = "",
) -> list[dict]:
    """TD-only wanted list (back-compat wrapper over build_wanted_plays)."""
    return [
        w for w in build_wanted_plays(
            game_id, rows, pid_to_name,
            def_pids=def_pids, away=away, home=home,
        )
        if w["kind"] == "td"
    ]


# ---------------------------------------------------------------------------
# Matching gate (pure)
# ---------------------------------------------------------------------------

def match_tweets(
    tweets: list[dict],
    wanted: list[dict],
    blockers: list[dict] | None = None,
) -> list[dict]:
    """Match tweets to wanted plays under the precision gate.

    tweets: [{id, text, created_at (ISO str or epoch), author}] where author
    is the X username. Returns clip dicts for utils.scorezone_store.

    blockers: wanted-shaped entries for highlight plays that already
    have a qualifying clip (from an earlier pass). They can never be
    claimed, but a tweet that fits one under the usual gates (official
    account, window, surname tier) is a duplicate of that play's clip
    -- the other official account's copy of the same video -- so it is
    skipped outright instead of downgrading to a nearby ordinary play.
    A wanted entry flagged ``"blocker": True`` is treated the same way.
    Claimable highlights are still resolved first: a blocker never
    suppresses a tweet the exactly-one highlight logic claims.
    """
    from utils.scorezone import _iso_to_epoch

    by_game: dict[str, list[dict]] = {}
    blocker_plays: list[dict] = list(blockers or [])
    for w in wanted or []:
        if w.get("blocker"):
            blocker_plays.append(w)
        else:
            by_game.setdefault(w["game_id"], []).append(w)
    blockers_by_game: dict[str, list[dict]] = {}
    for w in blocker_plays:
        blockers_by_game.setdefault(w["game_id"], []).append(w)

    def _ts(tweet) -> float:
        v = tweet.get("created_at")
        if isinstance(v, (int, float)):
            return float(v)
        return float(_iso_to_epoch(str(v or "")) or 0)

    matched_play_ids: set = set()
    # Highlight plays claimed earlier in THIS call, keyed like the
    # blockers: a later duplicate tweet that still fits one of them is
    # that play's clip arriving from the other official account, and
    # must be skipped rather than downgrade to an ordinary play.
    matched_highlights: dict = {}
    out: list[dict] = []
    for tweet in sorted(tweets or [], key=_ts):
        text = str(tweet.get("text") or "")
        if not text or is_roundup_caption(text):
            continue
        if not has_play_signal(text):
            # Surname-only post (celebration / fan moment / interview):
            # not the play, and skipping it leaves the play wantable
            # for the real broadcast clip.
            continue
        if tweet.get("graphic_media"):
            # Square/portrait social graphic ("TOUCHDOWN" card), not the
            # play. Skipping it leaves the play wantable for the real
            # broadcast clip instead of locking the graphic in.
            continue
        if tweet.get("non_video_media"):
            # The tweet's media is known and none of it is video: a
            # photo, an animated GIF, or no media at all. It can never
            # play, so it must not fill a clip slot (the old gate let
            # these through and the UI showed them as clips stuck on
            # "processing" forever). Skipping leaves the play wantable
            # for the real broadcast clip. Tweets whose media is simply
            # unknown (no flag) still match: a video whose MP4 variants
            # are still transcoding carries no flag and fills in later.
            continue
        author = str(tweet.get("author") or "")
        if not author:
            continue
        ts = _ts(tweet)
        if not ts:
            continue
        caption_tokens = _caption_tokens(text)
        td_signal = has_td_signal(text)
        scorer_hits = []
        passer_hits = []
        first_hits = []
        play_scorer_hits = []
        play_passer_hits = []
        play_first_hits = []
        blocker_hit = False

        def _fits(w) -> bool:
            """Surname-tier fit under the account + window gates."""
            if author.lower() not in {a.lower() for a in w["accounts"]}:
                return False
            if not (w["wallclock"] <= ts <= w["wallclock"] + _WINDOW_S):
                return False
            return (
                _any_surname_in_tokens(w["scorer_surnames"], caption_tokens)
                or _any_surname_in_tokens(
                    w.get("passer_surnames") or (), caption_tokens)
                or _any_surname_in_tokens(
                    w.get("scorer_first_names") or (), caption_tokens)
            )

        # Already-clipped highlights (earlier pass) and highlights
        # claimed earlier in this call: a fit means this tweet is a
        # duplicate of that play's clip, never another play's.
        for plays in blockers_by_game.values():
            if any(_fits(w) for w in plays):
                blocker_hit = True
                break
        if not blocker_hit and any(
                _fits(w) for w in matched_highlights.values()):
            blocker_hit = True
        for plays in by_game.values():
            for w in plays:
                if w["play_id"] in matched_play_ids:
                    continue
                if author.lower() not in {a.lower() for a in w["accounts"]}:
                    continue
                if not (w["wallclock"] <= ts <= w["wallclock"] + _WINDOW_S):
                    continue
                if td_signal and w.get("kind") != "td":
                    # A touchdown caption can only be a TD play's
                    # clip. A non-TD play that fits it (the same
                    # receiver's big gain, turnover or routine catch
                    # inside the window) is exactly the play the clip
                    # must NOT land on; recording the fit as a blocker
                    # hit also keeps the tweet from downgrading past
                    # the highlight tier to an ordinary play.
                    blocker_hit = True
                    continue
                # Highlight kinds (td / turnover / big_gain) form the
                # first tier; ordinary plays (kind="play") are collected
                # apart and consulted only when the highlight tier fits
                # nothing, so they can never block or steal a highlight
                # match (the same receiver's routine catch inside his
                # TD's window must not make the TD caption ambiguous).
                if w.get("kind") == "play":
                    s_list = play_scorer_hits
                    p_list = play_passer_hits
                    f_list = play_first_hits
                else:
                    s_list, p_list, f_list = scorer_hits, passer_hits, first_hits
                if _any_surname_in_tokens(
                        w["scorer_surnames"], caption_tokens):
                    s_list.append(w)
                elif _any_surname_in_tokens(
                        w.get("passer_surnames") or (), caption_tokens):
                    p_list.append(w)
                elif _any_surname_in_tokens(
                        w.get("scorer_first_names") or (), caption_tokens):
                    f_list.append(w)
        # A caption naming the scorer outranks one naming only the
        # passer: with two of the QB's TDs inside one window, "Burrow
        # finds Higgins" must land on Higgins' play, not die as
        # ambiguous against the earlier play the passer also fits.
        # A scorer FIRST name alone ("Emeka finishes the drive for 6!")
        # is the last resort, consulted only when no surname fits
        # anywhere, under the same exactly-one rule.
        candidates = scorer_hits or passer_hits or first_hits
        if not candidates and blocker_hit:
            # The tweet fits a highlight play that already has its
            # clip (or, on a TD caption, a non-TD highlight it can
            # never belong to): it is that highlight's duplicate, so
            # no ordinary play may claim it either.
            continue
        if not candidates:
            # No highlight play fits: an ordinary play may claim the
            # clip under the identical exactly-one rule.
            candidates = (
                play_scorer_hits or play_passer_hits or play_first_hits)
        if len(candidates) != 1:
            # Zero fits: not a clip for anything wanted. Two or more fits:
            # ambiguous (same scorer twice in a window, a cross-game surname
            # collision, a passer who threw two TDs in one window) --
            # precision wins, store nothing.
            continue
        w = candidates[0]
        scorer = next(
            (n for n in w["scorers"]
             if _surname_in_tokens(surname_of(n), caption_tokens)), ""
        )
        if not scorer:
            scorer = next(
                (n for n in w["scorers"]
                 if first_name_of(n)
                 and first_name_of(n) in caption_tokens), ""
            )
        if not scorer and w["scorers"]:
            # Passer-only caption ("BURROW. JA'MARR. TOUCHDOWN."): the
            # clip still belongs to the TD scorer's play, so the stored
            # scorer stays the scorer, not the passer.
            scorer = w["scorers"][0]
        matched_play_ids.add(w["play_id"])
        if w.get("kind") != "play":
            matched_highlights[(w["game_id"], w["play_id"])] = w
        tweet_id = str(tweet.get("id") or "")
        out.append({
            "game_id": w["game_id"],
            "play_id": w["play_id"],
            "tweet_id": tweet_id,
            "tweet_url": f"https://x.com/{author}/status/{tweet_id}",
            "author": author,
            "scorer": scorer,
            "tweet_ts": ts,
            "video_url": str(tweet.get("video_url") or ""),
            "poster_url": str(tweet.get("poster_url") or ""),
        })
    return out


# ---------------------------------------------------------------------------
# X API v2 fetching (bearer token from env; injectable for tests)
# ---------------------------------------------------------------------------

def _http_get_json(url: str, params: dict, bearer: str) -> dict:
    qs = urllib.parse.urlencode(params or {})
    req = urllib.request.Request(
        f"{url}?{qs}" if qs else url,
        headers={
            "Authorization": f"Bearer {bearer}",
            "User-Agent": "brfantasy-scorezone-clips/1.0",
        },
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


_MEDIA_PARAMS = {
    "expansions": "attachments.media_keys",
    "media.fields": "variants,preview_image_url,type",
    "tweet.fields": "created_at,attachments",
}

# The native player wants a phone-sized progressive MP4: the largest
# variant at or under this bitrate (720p on NFL posts), else the
# smallest available. HLS variants are skipped (mp4 plays everywhere).
_VIDEO_MAX_BITRATE = 2_500_000


def _media_map(data) -> dict:
    out = {}
    for md in ((data or {}).get("includes") or {}).get("media") or []:
        if isinstance(md, dict) and md.get("media_key"):
            out[md["media_key"]] = md
    return out


def _variant_dims(url: str):
    m = re.search(r"/(\d{2,5})x(\d{2,5})/", str(url or ""))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def video_url_qualifies(url: str) -> bool:
    """True when a stored clip video is the landscape broadcast cut.

    Team social graphics are square or portrait (their variant URLs carry
    the dims, e.g. /vid/avc1/720x720/); the actual play highlight is
    landscape. A graphic URL must not count as "has video": the play
    stays re-wantable so the real clip can replace it.
    """
    u = str(url or "")
    if not u:
        return False
    dims = _variant_dims(u)
    if dims is None:
        return True
    return dims[0] > dims[1]


def _best_video(tweet: dict, media_by_key: dict) -> dict:
    """{video_url, poster_url} for the tweet's first video, else {}.

    A video whose variants are square/portrait is a social graphic, not
    the play: it returns {"graphic_media": True} so the matcher skips
    the tweet entirely and the real broadcast clip can win instead.

    A tweet whose media is KNOWN to contain no video at all -- a photo,
    an animated GIF, or no attachments -- returns
    {"non_video_media": True}: it can never play, so the matcher must
    not let it fill a clip slot (before this flag, a photo post with a
    fitting caption stored as a clip and rendered as a Watch button
    stuck on "processing"). A video that is merely still transcoding
    (video media present, no MP4 variants yet) returns {} as before:
    unknown is not non-video, and the fill pass completes it later.
    """
    keys = ((tweet.get("attachments") or {}).get("media_keys")) or []
    if not keys:
        return {"non_video_media": True}
    saw_media = False
    saw_video = False
    for key in keys:
        md = media_by_key.get(key) or {}
        if not md:
            continue
        saw_media = True
        if md.get("type") != "video":
            continue
        saw_video = True
        mp4s = [
            v for v in md.get("variants") or []
            if v.get("content_type") == "video/mp4" and v.get("url")
        ]
        if not mp4s:
            continue
        mp4s.sort(key=lambda v: int(v.get("bit_rate") or 0))
        pick = mp4s[0]
        for v in mp4s:
            if int(v.get("bit_rate") or 0) <= _VIDEO_MAX_BITRATE:
                pick = v
        dims = _variant_dims(pick["url"])
        if dims is not None and dims[0] <= dims[1]:
            return {"graphic_media": True}
        return {
            "video_url": pick["url"],
            "poster_url": md.get("preview_image_url") or "",
        }
    if saw_media and not saw_video:
        # Every attached medium resolved and none of them was a video:
        # the tweet carries photo / GIF media only.
        return {"non_video_media": True}
    # A video medium was present but yielded no usable MP4 (still
    # transcoding), or no medium resolved at all: unknown, not
    # non-video -- the matcher may store it and the fill pass completes
    # it once X finishes the video.
    return {}


def _tweet_dict(tw: dict, username: str, media_by_key: dict) -> dict:
    out = {
        "id": str(tw["id"]),
        "text": tw.get("text") or "",
        "created_at": tw.get("created_at") or "",
        "author": username,
    }
    out.update(_best_video(tw, media_by_key))
    return out


class XClipFetcher:
    """Minimal user-tweets reader over the X API v2 endpoints."""

    def __init__(self, bearer: str, http_get=None, user_ids: dict | None = None):
        self._bearer = bearer
        self._http = http_get or _http_get_json
        self.user_ids: dict[str, str] = dict(user_ids or {})

    def user_id(self, username: str) -> str:
        if username in self.user_ids:
            return self.user_ids[username]
        data = self._http(
            f"{_X_API}/users/by/username/{urllib.parse.quote(username)}",
            {}, self._bearer,
        )
        uid = str(((data or {}).get("data") or {}).get("id") or "")
        if uid:
            self.user_ids[username] = uid
        return uid

    def user_tweets(
        self, username: str, since_id: str | None = None, max_results: int = 25
    ) -> list[dict]:
        uid = self.user_id(username)
        if not uid:
            return []
        params = {
            "max_results": max(5, min(100, int(max_results))),
            "exclude": "retweets,replies",
            **_MEDIA_PARAMS,
        }
        if since_id:
            params["since_id"] = str(since_id)
        data = self._http(f"{_X_API}/users/{uid}/tweets", params, self._bearer)
        media_by_key = _media_map(data)
        out = []
        for tw in (data or {}).get("data") or []:
            if isinstance(tw, dict) and tw.get("id"):
                out.append(_tweet_dict(tw, username, media_by_key))
        return out

    def lookup_media(self, tweet_ids: list[str]) -> dict:
        """{tweet_id: media dict} for specific tweets, via the lookup
        endpoint. Fills media onto clips matched while X was still
        transcoding the video: the timeline read that matched them is
        since_id-based and never returns the same tweet again, so the
        fill has to ask for those tweets by id."""
        ids = [str(t) for t in (tweet_ids or []) if t][:100]
        if not ids:
            return {}
        data = self._http(
            f"{_X_API}/tweets",
            {"ids": ",".join(ids), **_MEDIA_PARAMS},
            self._bearer,
        )
        media_by_key = _media_map(data)
        out = {}
        for tw in (data or {}).get("data") or []:
            if isinstance(tw, dict) and tw.get("id"):
                out[str(tw["id"])] = _best_video(tw, media_by_key)
        return out

    def user_tweets_window(
        self,
        username: str,
        start_ts: float,
        end_ts: float,
        *,
        max_pages: int = 20,
    ) -> list[dict]:
        """All of a user's tweets inside [start_ts, end_ts] (epoch seconds).

        Time-range read for the retroactive backfill: follows the API's
        pagination_token until the window is covered (bounded by max_pages
        so a runaway account can never turn into unbounded reads).
        """
        uid = self.user_id(username)
        if not uid:
            return []
        base = {
            "max_results": 100,
            "exclude": "retweets,replies",
            "start_time": _epoch_to_iso(start_ts),
            "end_time": _epoch_to_iso(end_ts),
            **_MEDIA_PARAMS,
        }
        out: list[dict] = []
        token = None
        for _ in range(max(1, int(max_pages))):
            params = dict(base)
            if token:
                params["pagination_token"] = token
            data = self._http(
                f"{_X_API}/users/{uid}/tweets", params, self._bearer)
            media_by_key = _media_map(data)
            for tw in (data or {}).get("data") or []:
                if isinstance(tw, dict) and tw.get("id"):
                    out.append(_tweet_dict(tw, username, media_by_key))
            token = ((data or {}).get("meta") or {}).get("next_token")
            if not token:
                break
        return out


def clip_stream_url(raw_url: str) -> str:
    """Same-origin stream URL for a stored twimg video URL.

    video.twimg.com refuses amplify video to browsers whose Referer is a
    foreign site (403, verified 2026-11-01; X's own hosts and requests
    with no Referer pass), so the native player cannot hotlink the file
    from our pages. Payloads therefore carry /api/clip-stream?u=... and
    the raw URL stays in the store untouched.
    """
    u = str(raw_url or "")
    if u.startswith("https://video.twimg.com/"):
        return "/api/clip-stream?u=" + urllib.parse.quote(u, safe="")
    return u


def _epoch_to_iso(ts: float) -> str:
    """Epoch seconds -> the ISO-8601 UTC form the X API time params take."""
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%SZ")


def _http_get_public_json(url: str, params: dict) -> dict:
    qs = urllib.parse.urlencode(params or {})
    req = urllib.request.Request(
        f"{url}?{qs}" if qs else url,
        headers={"User-Agent": "brfantasy-scorezone-clips/1.0",
                 "Accept": "application/json"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def games_final_on_date(date_str: str, *, http_get=None) -> list[str]:
    """Payload game ids (shared 'YYYYMMDD_AWAY@HOME' form) of FINAL games on YYYY-MM-DD.

    Uses ESPN's dated scoreboard and the same lookup extractor the store's
    discovery uses, so the ids line up with the play store's keys.
    """
    from utils.scorezone import extract_espn_scoreboard_lookup

    yyyymmdd = str(date_str or "").replace("-", "")
    if len(yyyymmdd) != 8:
        return []
    get = http_get or _http_get_public_json
    payload = get(
        "https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard",
        {"dates": yyyymmdd, "limit": "100"},
    )
    out: set[str] = set()
    for game in (extract_espn_scoreboard_lookup(payload) or {}).values():
        if not isinstance(game, dict):
            continue
        gid = str(game.get("gameID") or "")
        if gid and str(game.get("gameStatusCode") or "") == "2":
            out.add(gid)
    return sorted(out)


# ---------------------------------------------------------------------------
# Backfill orchestration (retroactive, for finished games)
# ---------------------------------------------------------------------------

_READ_COST_USD = 0.005       # X API pay-per-use, per post read
_BACKFILL_PAD_S = 15 * 60    # fetch window padding around the wanted plays


def _player_name_maps(nfl_players: dict) -> tuple[dict, set]:
    """(pid -> full name, DEF pids) from the global player index."""
    pid_to_name: dict[str, str] = {}
    def_pids: set = set()
    for pid, p in (nfl_players or {}).items():
        if not isinstance(p, dict):
            continue
        if str(p.get("position") or "") == "DEF":
            def_pids.add(str(pid))
        name = p.get("full_name") or ""
        if name:
            pid_to_name[str(pid)] = str(name)
    return pid_to_name, def_pids


def _rows_from_espn_summary(game_id: str, nfl_players: dict, week: int,
                            season: int):
    """Stored-shape play rows for a finished game via the collect path.

    Mirrors poll_once: name maps from the store, then fetch_alt_pbp_plays
    with ESPN only (the archived summary still carries per-play wallclock,
    which stored rows for older games may lack).
    """
    from utils.scorezone import fetch_alt_pbp_plays, parse_game_id
    from utils.scorezone_store import _build_def_pid_map, _build_name_maps

    _date, away, home = parse_game_id(game_id)
    name_to_pid, meta = _build_name_maps(nfl_players, {away, home})
    return fetch_alt_pbp_plays(
        game_id,
        season=season,
        week=week,
        name_to_pid=name_to_pid,
        team_to_def_pid=_build_def_pid_map(nfl_players),
        player_meta_by_pid=meta,
        live=False,
        final=True,
        providers=("espn",),
    ) or []


def purge_nonvideo_clips(
    season: int,
    game_ids: list[str],
    *,
    fetcher,
    dry_run: bool = False,
) -> dict:
    """Evict stored clips whose tweet turns out to carry no video.

    Rows stored before the non-video gate landed (photo / GIF / text
    posts matched on caption alone) sit in redzone_play_clips with an
    empty video_url, indistinguishable in the store from a real clip
    whose video is still transcoding. The difference is knowable only
    by re-reading the tweet: this asks X for each stored clip whose
    video_url does not qualify (empty or portrait), and deletes the
    rows the lookup flags non_video_media, so their plays become
    re-wantable in the same backfill run. Clips with a qualifying
    landscape video are never looked up or touched; a tweet the lookup
    shows as a still-transcoding video is kept. Returns
    {"checked", "purged"} (purged is 0 under dry_run).
    """
    from utils.scorezone_store import delete_play_clips_by_tweet, get_play_clips

    existing = get_play_clips(int(season), [str(g) for g in game_ids or []])
    suspects = {
        key: clip for key, clip in (existing or {}).items()
        if clip.get("tweet_id")
        and not video_url_qualifies(clip.get("video_url"))
    }
    if not suspects:
        return {"checked": 0, "purged": 0}
    try:
        media = fetcher.lookup_media(
            [c.get("tweet_id") for c in suspects.values()])
    except Exception as exc:
        logger.warning("[scorezone-clips] purge lookup failed: %s", exc)
        return {"checked": len(suspects), "purged": 0}
    doomed = [
        str(clip["tweet_id"]) for clip in suspects.values()
        if (media.get(str(clip.get("tweet_id") or "")) or {}).get(
            "non_video_media")
    ]
    purged = 0
    if doomed and not dry_run:
        try:
            purged = delete_play_clips_by_tweet(int(season), doomed)
        except Exception as exc:
            logger.warning("[scorezone-clips] purge delete failed: %s", exc)
    return {"checked": len(suspects), "purged": purged,
            "flagged": len(doomed)}


def run_clip_backfill(
    season: int,
    game_ids: list[str],
    *,
    fetcher,
    nfl_players: dict,
    dry_run: bool = False,
    rows_for_game=None,
    week: int = 1,
    drop_tweet_ids=(),
    purge_nonvideo: bool = False,
) -> dict:
    """Retroactively match clips for finished games. Fail-soft per game.

    Unlike the live pass there is no recency gate: wanted plays come from
    ESPN's archived summary (rows carry wallclock) and tweets are read by
    time range, so a game from days ago matches exactly like a live one.
    Returns {"games": [per-game stats], totals...}; per-game stats carry
    wanted / tweets / matched / stored (stored is 0 under dry_run).

    drop_tweet_ids first evicts stored clips carrying those tweet ids
    (a wrongly matched clip, e.g. a fan-moment post stored as a TD's
    highlight), so the freed play is re-wanted and re-matched in the
    same run. Ignored under dry_run: a dry run deletes nothing.
    """
    from utils.scorezone import parse_game_id
    from utils.scorezone_store import get_play_clips, upsert_play_clip

    dropped = 0
    if drop_tweet_ids and not dry_run:
        from utils.scorezone_store import delete_play_clips_by_tweet

        try:
            dropped = delete_play_clips_by_tweet(
                int(season), [str(t) for t in drop_tweet_ids])
        except Exception as exc:
            logger.warning(
                "[scorezone-clips] backfill clip drop failed: %s", exc)

    purged = 0
    if purge_nonvideo:
        # Evict picture/GIF "clips" stored before the non-video gate,
        # first, so their plays are re-wanted below. Under dry_run the
        # purge only reports what it would delete.
        try:
            purge_stats = purge_nonvideo_clips(
                int(season), game_ids, fetcher=fetcher, dry_run=dry_run)
            purged = purge_stats.get("flagged", 0) if dry_run else (
                purge_stats.get("purged", 0))
        except Exception as exc:
            logger.warning(
                "[scorezone-clips] backfill purge failed: %s", exc)

    pid_to_name, def_pids = _player_name_maps(nfl_players)
    totals = {"wanted": 0, "tweets": 0, "matched": 0, "stored": 0}
    games_out: list[dict] = []
    for gid in game_ids or []:
        gid = str(gid)
        gstats = {"game_id": gid, "wanted": 0, "tweets": 0,
                  "matched": 0, "stored": 0, "error": ""}
        games_out.append(gstats)
        try:
            try:
                _date, away, home = parse_game_id(gid)
            except Exception:
                away = home = ""
            rows = (
                rows_for_game(gid) if rows_for_game is not None
                else _rows_from_espn_summary(gid, nfl_players, week,
                                             int(season))
            )
            existing = get_play_clips(int(season), [gid])
            wanted = []
            blockers = []
            for w in build_wanted_plays(
                gid, rows or [], pid_to_name,
                def_pids=def_pids, away=away, home=home,
            ):
                if (
                    (gid, w["play_id"]) in existing
                    and video_url_qualifies(
                        existing[(gid, w["play_id"])].get("video_url"))
                ):
                    # Already clipped: not claimable, but a highlight
                    # still blocks duplicate copies of its clip (the
                    # other official account's post) from downgrading
                    # to a neighbouring ordinary play.
                    if w.get("kind") != "play":
                        blockers.append(w)
                    continue
                wanted.append(w)
            gstats["wanted"] = len(wanted)
            if wanted:
                start = min(w["wallclock"] for w in wanted) - _BACKFILL_PAD_S
                end = max(w["wallclock"] for w in wanted) + _BACKFILL_PAD_S
                accounts = sorted({a for w in wanted for a in w["accounts"]})
                tweets: list[dict] = []
                for account in accounts:
                    try:
                        tweets.extend(
                            fetcher.user_tweets_window(account, start, end))
                    except Exception as exc:
                        logger.warning(
                            "[scorezone-clips] backfill fetch failed "
                            "game=%s account=%s: %s", gid, account, exc)
                gstats["tweets"] = len(tweets)
                matches = match_tweets(tweets, wanted, blockers=blockers)
                gstats["matched"] = len(matches)
                if not dry_run:
                    for clip in matches:
                        if upsert_play_clip(
                                int(season), clip["game_id"],
                                clip["play_id"], clip):
                            gstats["stored"] += 1
        except Exception as exc:
            gstats["error"] = str(exc)
            logger.warning(
                "[scorezone-clips] backfill failed game=%s: %s", gid, exc)
        for key in totals:
            totals[key] += gstats[key]
    return {
        "games": games_out,
        **totals,
        "dropped": dropped,
        "purged": purged,
        "read_cost_usd": round(totals["tweets"] * _READ_COST_USD, 2),
        "dry_run": bool(dry_run),
    }


# ---------------------------------------------------------------------------
# Pass orchestration
# ---------------------------------------------------------------------------

def _load_state() -> dict:
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            row = conn.execute(
                "SELECT value FROM app_state WHERE key = %s", (_STATE_KEY,)
            ).fetchone()
        raw = row["value"] if isinstance(row, dict) else (row[0] if row else None)
        state = json.loads(raw) if raw else {}
        return state if isinstance(state, dict) else {}
    except Exception:
        return {}


def _save_state(state: dict) -> None:
    from dashboard_services.db import get_conn

    try:
        with get_conn() as conn:
            conn.execute(
                """INSERT INTO app_state (key, value) VALUES (%s, %s)
                   ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value""",
                (_STATE_KEY, json.dumps(state)),
            )
            conn.commit()
    except Exception as exc:
        logger.debug("[scorezone-clips] state write failed: %s", exc)


def maybe_run_clip_pass(
    season: int,
    games: list[dict],
    nfl_players: dict,
    *,
    now: float | None = None,
    fetcher=None,
) -> dict:
    """One clip-matching pass over the store's current games. Fail-soft.

    Returns stats ({} when the pass was gated off: no bearer token, inside
    the throttle window, or no game in scope). Never raises.
    """
    global _last_pass_ts
    ts_now = time.time() if now is None else float(now)
    if fetcher is None:
        if ts_now - _last_pass_ts < _THROTTLE_S:
            return {}
        bearer = os.environ.get("X_BEARER_TOKEN") or ""
        if not bearer:
            return {}
    _last_pass_ts = ts_now

    try:
        from utils.scorezone import parse_game_id
        from utils.scorezone_store import (
            get_play_clips,
            get_plays,
            upsert_play_clip,
        )

        gids = [
            str(g.get("game_id") or "")
            for g in (games or [])
            if g.get("game_id") and (g.get("live") or g.get("final"))
        ]
        if not gids:
            return {}
        pid_to_name, def_pids = _player_name_maps(nfl_players)

        rows_by_game = get_plays(int(season), gids)
        existing = get_play_clips(int(season), gids)
        wanted: list[dict] = []
        blockers: list[dict] = []
        pending: dict = {}
        wallclocks: dict = {}
        for gid in gids:
            try:
                _date, away, home = parse_game_id(gid)
            except Exception:
                away = home = ""
            for w in build_wanted_plays(
                gid, rows_by_game.get(gid) or [], pid_to_name,
                def_pids=def_pids, away=away, home=home,
            ):
                wallclocks[(gid, w["play_id"])] = w["wallclock"]
                prev = existing.get((gid, w["play_id"]))
                if prev and video_url_qualifies(prev.get("video_url")):
                    # Already clipped: not claimable, but a highlight
                    # still blocks duplicate copies of its clip (the
                    # other official account's post) from downgrading
                    # to a neighbouring ordinary play.
                    if w.get("kind") != "play":
                        blockers.append(w)
                    continue
                if w["wallclock"] - 120 <= ts_now <= (
                    w["wallclock"] + _WINDOW_S + _FETCH_GRACE_S
                ):
                    wanted.append(w)
                    if prev and prev.get("tweet_id"):
                        # Matched already, but its video was still
                        # transcoding when the matching fetch saw it.
                        pending[(gid, w["play_id"])] = prev
        # The match window closes 17 minutes after the play, but X has
        # been observed finishing a clip's video 30+ minutes after the
        # post. Any stored clip still missing its video stays
        # fill-eligible for 48h, long past the window above.
        for (gid, play_id), prev in existing.items():
            if (gid, play_id) in pending or not prev.get("tweet_id"):
                continue
            if video_url_qualifies(prev.get("video_url")):
                continue
            wallclock = wallclocks.get((gid, play_id))
            if wallclock is not None and ts_now - wallclock <= _FILL_WINDOW_S:
                pending[(gid, play_id)] = prev
        if not wanted and not pending:
            return {"wanted": 0}

        accounts = sorted({a for w in wanted for a in w["accounts"]})
        own_fetcher = fetcher is None
        state = _load_state() if own_fetcher else {}
        if own_fetcher:
            fetcher = XClipFetcher(
                bearer, user_ids=state.get("user_ids") or {}
            )
        since = state.get("since") or {}
        tweets: list[dict] = []
        for account in accounts:
            try:
                got = fetcher.user_tweets(account, since_id=since.get(account))
            except Exception as exc:
                logger.warning(
                    "[scorezone-clips] fetch failed account=%s: %s", account, exc
                )
                continue
            tweets.extend(got)
            if got:
                try:
                    since[account] = str(max(int(t["id"]) for t in got))
                except Exception:
                    pass
        # Second look: the since_id cursor above is a one-way ratchet --
        # a clip tweet fetched in a pass before its play was stored (or
        # before the play's row carried a wallclock) scrolls behind the
        # cursor and the incremental read never returns it again, so the
        # play missed forever even though the tweet was seen. Any wanted
        # play still unmatched _RESCAN_AFTER_S after it happened gets ONE
        # time-window re-read per account (the backfill's fetcher),
        # anchored on the oldest such play; the plays it covers are
        # marked in state so the re-read fires once per play, not on
        # every pass. Precision is unchanged: the re-read feeds the same
        # match_tweets gate.
        window_fetch = getattr(fetcher, "user_tweets_window", None)
        if window_fetch is not None and wanted:
            rescan_state = state.get("rescan") or {}
            seen_ids = {str(t.get("id") or "") for t in tweets}
            for account in accounts:
                eligible = [
                    w for w in wanted
                    if account in w["accounts"]
                    # Ordinary plays never trigger a re-read: there is
                    # one every few snaps, so the second look would fire
                    # on nearly every pass and multiply paid reads. They
                    # still match off the incremental read above, and
                    # the backfill's time-range read covers them later.
                    and w.get("kind") != "play"
                    and ts_now - w["wallclock"] >= _RESCAN_AFTER_S
                    and (w["game_id"], w["play_id"]) not in pending
                    and f'{w["game_id"]}:{w["play_id"]}' not in rescan_state
                ]
                if not eligible:
                    continue
                start = min(w["wallclock"] for w in eligible) - 60
                end = max(w["wallclock"] for w in eligible) + _WINDOW_S + 60
                try:
                    extra = window_fetch(account, start, end)
                except Exception as exc:
                    logger.warning(
                        "[scorezone-clips] rescan failed account=%s: %s",
                        account, exc,
                    )
                    continue
                for t in extra or []:
                    tid = str(t.get("id") or "")
                    if tid and tid not in seen_ids:
                        seen_ids.add(tid)
                        tweets.append(t)
                for w in eligible:
                    rescan_state[f'{w["game_id"]}:{w["play_id"]}'] = ts_now
            state["rescan"] = rescan_state
        matches = match_tweets(tweets, wanted, blockers=blockers)
        matched = 0
        for clip in matches:
            if upsert_play_clip(int(season), clip["game_id"], clip["play_id"], clip):
                matched += 1
        filled = 0
        if pending:
            # The since_id timeline never returns a matched tweet again,
            # so ask for the pending clips' tweets by id and fill the
            # media that has finished transcoding since the match.
            try:
                media = fetcher.lookup_media(
                    [p.get("tweet_id") for p in pending.values()])
            except Exception as exc:
                logger.warning("[scorezone-clips] media lookup failed: %s", exc)
                media = {}
            for (gid, pid), prev in pending.items():
                info = media.get(str(prev.get("tweet_id") or "")) or {}
                if not info.get("video_url"):
                    continue
                clip = {
                    "tweet_id": prev.get("tweet_id"),
                    "tweet_url": prev.get("tweet_url"),
                    "author": prev.get("author"),
                    "scorer": prev.get("scorer"),
                    "tweet_ts": prev.get("tweet_ts") or prev.get("ts"),
                    "video_url": info["video_url"],
                    "poster_url": info.get("poster_url") or "",
                }
                if upsert_play_clip(int(season), gid, pid, clip):
                    filled += 1
        if own_fetcher:
            state["user_ids"] = fetcher.user_ids
            state["since"] = since
            # state["rescan"] was updated in place above when a second
            # look fired; it rides along on this same save.
            _save_state(state)
        logger.info(
            "[scorezone-clips] wanted=%s tweets=%s matched=%s filled=%s",
            len(wanted), len(tweets), matched, filled,
        )
        return {"wanted": len(wanted), "tweets": len(tweets),
                "matched": matched, "filled": filled}
    except Exception as exc:
        logger.warning("[scorezone-clips] pass failed: %s", exc)
        return {}
