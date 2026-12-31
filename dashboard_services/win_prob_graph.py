"""Win % graph: rebuild a matchup's win-probability line from saved plays.

Kaedon's design (approved 2026-12-15): the graph is rebuilt, not stored.
(Amended 2026-12-29: a FINAL graph's built series is frozen on first
build so finished matchups keep their graph forever; the rebuild remains
the source while plays exist and overwrites the freeze. See
``win_graph_freeze``.)
ScoreZone already saves every play it sees into ``redzone_plays`` (pid
resolved, league agnostic, one row per involved player per play). When a
viewer expands the win % bar on a matchup, this module rebuilds that
matchup's line on demand: take the two starting lineups, walk their plays
in real time order, and after each play recompute the win probability with
the site's own model (``matchups.compute_win_prob``) using banked points
scored under the VIEWING league's scoring settings and the remaining
projection each player's game state implies (``live_final_from_frac`` via
``compute_win_prob``'s frac path). Each play is one series point; a play
whose swing clears the site's turning-point threshold
(``sunday_drama._TURNING_POINT_MIN_SWING``) is a key play, capped at the
eight biggest. Because the rebuild always reads the current (corrected)
play rows, the line ends at the official final score: nothing is frozen.

A point's swing is PLAY-POINTS-ONLY: it is the probability change from
banking that play's points, computed after the step's game-state updates
(clock fraction, game started/final flips) are applied but before the
points land. State changes still move the LINE (``left_prob`` is always
the full recompute); they are simply never credited to a play, so a
0.20-point run that happens to coincide with a clock plunge or a game
flipping final cannot be labelled a +24% key play.

A starter ruled out mid-game (Kaedon 2026-12-20) is a step of its own:
the live slide poll that first observes the Out designation records a
timestamped mark in ``sunday_drama``'s injury-marks store, and the
rebuild zeroes his remaining projection from that observed moment,
marking the step as a key moment ("Ruled Out") when its swing clears
the same threshold. No mark, no step: the time is never invented.
The step is plotted at its sweep position (clamped between the
previous point and the next play), never at a window edge its prob
did not happen at, and the returned series is guaranteed x-monotonic
(see build_series) -- a step computed from a late sweep state can
never send the drawn line backwards.

Availability is Thursday through Tuesday of the matchup week, and, since
2026-12-29, every finished week of the current season after that: the
first successful final rebuild is frozen by the endpoint
(``win_graph_freeze``) so the graph survives the play store's 7-day
retention and the Tuesday state-week rollover. Matchups with no captured
plays and no freeze get no graph: every public entry point fails soft to
"unavailable" rather than inventing data.

The series math lives in pure helpers (window bucketing, game-clock
fractions, key-play selection, the sweep itself) so it is testable without
a database; the store read is a thin wrapper the endpoint monkeypatches
in tests the same way the ScoreZone store tests do.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

log = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")

# Equal-width axis windows, NOT true time scale. Index 0 is the flat
# pregame stretch; play windows follow it. The Saturday window exists
# ONLY in a series whose slate actually has a Saturday game (Kaedon
# 2026-12-19: the label shows when there are Saturday games, and only
# then): late-season Saturday slates are a regular part of the NFL
# calendar, and before this a Saturday game's plays bucketed to None
# and were dropped from the series whole -- its points never banked
# and its players read as not-started in every recompute.
WINDOWS = ["Pregame", "Thu night", "Sun 1 PM", "Sun 4 PM", "Sun night", "Mon night"]
WINDOWS_SAT = ["Pregame", "Thu night", "Saturday", "Sun 1 PM", "Sun 4 PM", "Sun night", "Mon night"]

# A play is a key play when it swings the left win probability by at least
# the site's existing turning-point threshold; at most this many are kept.
KEY_MIN_SWING = 0.05
KEY_CAP = 8

# A regulation NFL game's typical wall-clock length. Used ONLY as the
# live-span fallback when a current-window game's clock cannot be read
# (see the live span extension in build_series): it places points on
# the axis, it never feeds a probability or a score.
LIVE_GAME_WALL_SECONDS = 3.25 * 3600.0


def window_for_ts(ts: Any, has_sat: bool = False) -> Optional[int]:
    """Axis window for a play observed at epoch ``ts`` (ET rules).

    Windows follow kickoff slots, and the store's observed_at is within a
    minute or so of the real play, so ET wall-clock bucketing is honest:
    Thursday games are the night window; Sunday splits at the 1 PM / 4 PM /
    night kickoffs; Monday night is its own window. When the slate has a
    Saturday game (``has_sat``), Saturday takes the window after Thursday
    and every later window shifts by one, so the axis the client draws
    (labels travel with the series) matches the indices here. A Saturday
    play in a series WITHOUT Saturday games still returns None, as does
    anything outside the Thu-Mon slate (a Wednesday or Tuesday stray):
    the play is dropped from the series rather than misplaced.
    """
    try:
        dt = datetime.fromtimestamp(float(ts), tz=_ET)
    except (TypeError, ValueError, OSError, OverflowError):
        return None
    wd = dt.weekday()  # Mon=0 .. Sun=6
    shift = 1 if has_sat else 0
    if wd == 3:  # Thursday
        return 1
    if wd == 5:  # Saturday
        return 2 if has_sat else None
    if wd == 6:  # Sunday
        minutes = dt.hour * 60 + dt.minute
        if minutes < 16 * 60 + 15:
            return 2 + shift
        if minutes < 19 * 60 + 45:
            return 3 + shift
        return 4 + shift
    if wd == 0:  # Monday
        return 5 + shift
    return None


def _is_saturday_ts(ts: Any) -> bool:
    try:
        return datetime.fromtimestamp(float(ts), tz=_ET).weekday() == 5
    except (TypeError, ValueError, OSError, OverflowError):
        return False


def graph_window_open(now: datetime, cur_season: Any, cur_week: Any,
                      season: Any, week: Any) -> bool:
    """Availability gate for the win % graph.

    ``now`` is timezone-aware. The CURRENT NFL week keeps the original
    Thu-Tue window (Wednesday is the dead day between slates). A FINISHED
    week of the current season (requested week earlier than the current
    NFL week) is always open: Sleeper rolls its state week to the next
    week on Tuesday while the just-finished week is still the display
    week, and the old current-week-only gate killed every finished
    matchup's graph that morning (Kaedon, 2026-12-29). Past weeks are
    served from the play rebuild while the plays survive, and from the
    frozen series (win_graph_freeze) once they are pruned. Future weeks
    and other seasons stay closed.
    """
    try:
        season_i = int(season)
        week_i = int(week)
        cur_week_i = int(cur_week)
        if season_i != int(cur_season):
            return False
    except (TypeError, ValueError):
        return False
    if week_i < 1 or week_i > cur_week_i:
        return False
    if week_i < cur_week_i:
        return True
    if now.tzinfo is None:
        now = now.replace(tzinfo=_ET)
    return now.astimezone(_ET).weekday() != 2  # not Wednesday


def game_frac_remaining(quarter: Any, clock: Any) -> Optional[float]:
    """Fraction of regulation left at a play, from its quarter/clock.

    ``clock`` is the time remaining in the quarter ("10:47", "0:32", or a
    bare seconds count). Overtime (quarter 5+) is 0.0: the game is in
    sudden death and the model banks what is scored. Unparseable input
    returns None so the caller can hold the last known fraction.
    """
    try:
        q = int(str(quarter).strip())
    except (TypeError, ValueError):
        return None
    if q >= 5:
        return 0.0
    if q < 1:
        return None
    secs: Optional[float] = None
    if isinstance(clock, (int, float)) and not isinstance(clock, bool):
        secs = float(clock)
    else:
        text = str(clock or "").strip()
        if not text:
            return None
        parts = text.split(":")
        try:
            if len(parts) == 2:
                secs = int(parts[0]) * 60 + float(parts[1])
            elif len(parts) == 1:
                secs = float(parts[0])
        except ValueError:
            return None
    if secs is None:
        return None
    secs = max(0.0, min(900.0, secs))
    return max(0.0, min(1.0, ((4 - q) * 900.0 + secs) / 3600.0))


def _play_points(stat_line: Any, scoring_settings: dict, pos: str) -> float:
    """Fantasy points one play's stat_line delta is worth under the
    viewing league's scoring. Lines the scorer cannot price count 0."""
    if not isinstance(stat_line, dict) or not stat_line:
        return 0.0
    try:
        from utils.fantasy_scoring import week_stats_line_points
        pts = week_stats_line_points(stat_line, scoring_settings or {}, pos or "")
    except Exception:
        log.debug("win graph play scoring failed", exc_info=True)
        return 0.0
    try:
        return float(pts) if pts is not None else 0.0
    except (TypeError, ValueError):
        return 0.0


def _yds(value: Any) -> Optional[int]:
    try:
        return int(round(float(value)))
    except (TypeError, ValueError):
        return None


def _yard_phrase(yds: Optional[int], noun: str) -> str:
    """'16 Yard Touchdown Catch' / 'Touchdown Catch' when yards unknown."""
    if yds is None:
        return noun
    return f"{yds} Yard {noun}"


def short_play_text(stat_line: Any, is_td: bool = False) -> str:
    """Succinct key-play label from the hero's own stat line, never the
    raw booth narrative (Kaedon 2026-12-17: '16 yard touchdown catch',
    not 'D Lawrence passes the ball deep right to ...'), in title case
    (Kaedon 2026-12-17: 'use some caps in the sentences').

    Built only from what the line actually records; a line that carries
    nothing classifiable returns "" and the caller falls back to the raw
    play text rather than inventing a description.
    """
    if not isinstance(stat_line, dict) or not stat_line:
        return ""

    def g(*keys: str) -> float:
        for k in keys:
            try:
                v = float(stat_line.get(k) or 0)
            except (TypeError, ValueError):
                continue
            if v:
                return v
        return 0.0

    # Touchdowns outrank conversions: a line that carries BOTH a TD and
    # a two-point key (ScoreZone packs a TD and its conversion into one
    # booth line, and the merged extractor accumulates both onto the
    # scorer's line) is the touchdown. The conversion is reported
    # separately as the key play's secondary text (see build_series);
    # a line with ONLY conversion keys still labels as a conversion.
    # Defensive scores / takeaways.
    if g("def_td"):
        if g("def_int"):
            return "Interception Return Touchdown"
        if g("fum_rec"):
            return "Fumble Return Touchdown"
        return "Defensive Touchdown"
    if g("rec_td") or (is_td and g("rec", "rec_yds")):
        return _yard_phrase(_yds(g("rec_yds")), "Touchdown Catch")
    if g("rush_td") or (is_td and g("carries", "rush_yds")):
        return _yard_phrase(_yds(g("rush_yds")), "Rushing Touchdown")
    if g("pass_td"):
        return _yard_phrase(_yds(g("pass_yds")), "Touchdown Pass")
    # Two-point conversions carry their own keys, never scrimmage yards.
    if g("rec_2pt"):
        return "Two-Point Conversion Catch"
    if g("rush_2pt"):
        return "Two-Point Conversion Run"
    if g("pass_2pt"):
        return "Two-Point Conversion Pass"
    if g("fgm"):
        dist = _yds(g("fg_yds", "fg_long"))
        return _yard_phrase(dist, "Field Goal") if dist else "Field Goal"
    if g("xpm"):
        return "Extra Point"
    if g("def_int"):
        return "Interception"
    if g("fum_rec"):
        return "Fumble Recovery"
    if g("fum_lost"):
        return "Fumble Lost"
    if g("rec", "rec_yds"):
        return _yard_phrase(_yds(g("rec_yds")), "Catch")
    if g("carries", "rush_yds"):
        return _yard_phrase(_yds(g("rush_yds")), "Run")
    if g("pass_yds"):
        return _yard_phrase(_yds(g("pass_yds")), "Pass")
    if g("sacks"):
        return "Sack"
    return ""


_TWO_POINT_KEYS = ("rec_2pt", "rush_2pt", "pass_2pt")
_TD_KEYS = ("pass_td", "rec_td", "rush_td", "def_td")


def _line_val(stat_line: Any, key: str) -> float:
    if not isinstance(stat_line, dict):
        return 0.0
    try:
        return float(stat_line.get(key) or 0)
    except (TypeError, ValueError):
        return 0.0


def _two_point_text(stat_line: Any) -> str:
    """Conversion label for a line carrying a two-point key, else ''."""
    if _line_val(stat_line, "rec_2pt"):
        return "Two-Point Conversion Catch"
    if _line_val(stat_line, "rush_2pt"):
        return "Two-Point Conversion Run"
    if _line_val(stat_line, "pass_2pt"):
        return "Two-Point Conversion Pass"
    return ""


def _slot_has_td(slot: dict) -> bool:
    for row in slot["rows"]:
        if row.get("is_td"):
            return True
        line = row.get("stat_line")
        if any(_line_val(line, k) for k in _TD_KEYS):
            return True
    return False


def _slot_conversion_text(slot: dict) -> str:
    for row in slot["rows"]:
        text = _two_point_text(row.get("stat_line"))
        if text:
            return text
    return ""


def _merge_conversion_slots(placed: List[dict]) -> List[dict]:
    """Fold a conversion-only play into the touchdown it followed.

    A TD and its two-point try are ONE scoring sequence (Kaedon
    2026-12-18: the popover credited Herbert's conversion pass with
    the TD's +6.56). ScoreZone usually packs both into a single booth
    line (one play), but when the try arrives as its own play it must
    not become a separate series point / key play: fold its rows into
    the immediately preceding play of the same game when that play is
    a touchdown, keeping the TD's timestamp and position. A conversion
    with no preceding TD play in the same game is left alone.
    """
    merged: List[dict] = []
    for slot in placed:
        if (
            merged
            and _slot_conversion_text(slot)
            and not _slot_has_td(slot)
            and merged[-1]["game_id"] == slot["game_id"]
            and _slot_has_td(merged[-1])
        ):
            merged[-1]["rows"].extend(slot["rows"])
            merged[-1]["_conv_text"] = _slot_conversion_text(slot)
            continue
        merged.append(slot)
    return merged


def _game_teams(game_id: str) -> tuple:
    """NFL team abbreviations encoded in a ScoreZone game id
    ("20260927_KC@BUF" -> ("KC", "BUF")); () when the id has another shape."""
    tail = str(game_id or "").rsplit("_", 1)[-1]
    if "@" not in tail:
        return ()
    a, b = tail.split("@", 1)
    a, b = a.strip().upper(), b.strip().upper()
    return (a, b) if a and b else ()


def select_key_points(points: List[dict], min_swing: float = KEY_MIN_SWING,
                      cap: int = KEY_CAP) -> List[dict]:
    """Mark key plays in place: swing >= ``min_swing``, at most ``cap`` of
    them (the biggest; ties keep the earlier play). Points are series
    dicts whose ``swing`` was recorded during the sweep. Returns the
    selected points in series order."""
    cands = [p for p in points if abs(float(p.get("swing") or 0.0)) >= min_swing]
    if len(cands) > cap:
        ranked = sorted(
            cands,
            key=lambda p: (-abs(float(p.get("swing") or 0.0)), p.get("seq_no", 0)),
        )
        keep = {id(p) for p in ranked[:cap]}
        cands = [p for p in cands if id(p) in keep]
    for p in points:
        p["key"] = None
    for p in cands:
        p["key"] = p.get("_key_info")
    return cands


def build_series(
    *,
    left_starters: List[dict],
    right_starters: List[dict],
    proj_map: Dict[str, float],
    scoring_settings: Optional[dict],
    plays: List[dict],
    win_prob_fn: Optional[Callable] = None,
    now_ts: Optional[float] = None,
    is_final: bool = False,
    injury_events: Optional[List[dict]] = None,
) -> Optional[dict]:
    """Rebuild the win-probability series for one matchup.

    Starters are slide-shaped dicts ({pid, name, pos, nfl, ...}); ``plays``
    are raw ``redzone_plays`` payloads (with ``_observed_ts`` attached, as
    ``get_plays_for_pids`` returns). Returns None when no starter play was
    captured: no graph, never a fabricated one. Otherwise returns
    {points, left, right} where each point carries x (0..6 axis units),
    window, ts, left_prob, both banked totals, and, for key plays, a
    ``key`` dict {pid, name, side, pts, text}.

    Live clipping (Kaedon 2026-12-17): when ``now_ts`` is given and the
    matchup is not final, the series covers elapsed time only. Plays
    observed after ``now_ts`` are dropped, no terminal point is carried
    flat across future windows, and the result carries ``live: True``
    plus ``elapsed_windows`` (Pregame + windows that have begun + the
    NEXT upcoming window, Kaedon 2026-12-20) so the client ends the
    line at the last elapsed point, labels only the shown windows,
    and leaves the next window standing empty for the line to grow
    into. A final matchup (``is_final``) always renders the full week.

    ``injury_events`` are {pid, ts} first-observation marks for
    starters ruled out mid-game (recorded by sunday_drama from the
    live slide poll that first saw the Out designation; ScoreZone's
    play stream carries no injury timestamp, and no time is ever
    invented here). Each event becomes its own step in the sweep at
    its observed ts: from that point on the player's remaining
    projection is zero in every recompute (via compute_win_prob's
    injury_by_pid), and the step's swing is eligible for key-play
    selection like any other point, labelled "Ruled Out". An event
    whose player's game has no captured plays cannot be placed
    honestly and is skipped. When events are given, ``win_prob_fn``
    must accept the ``injury_by_pid`` kwarg (the default does).
    """
    live_clip = now_ts is not None and not is_final
    from dashboard_services import matchups as _m

    # The deterministic-odds override in _prob belongs to the real
    # model path: a caller-supplied win_prob_fn (the sweep-mechanics
    # tests stub one in) owns its own numbers end to end.
    _default_prob_fn = win_prob_fn is None
    if win_prob_fn is None:
        win_prob_fn = _m.compute_win_prob
    scoring = scoring_settings or {}

    starters: Dict[str, dict] = {}
    side_of: Dict[str, str] = {}
    for side, rows in (("left", left_starters), ("right", right_starters)):
        for p in rows or []:
            if not isinstance(p, dict):
                continue
            pid = str(p.get("pid") or "")
            if not pid or pid in starters:
                continue
            starters[pid] = {
                "pid": pid,
                "name": str(p.get("name") or ""),
                "pos": str(p.get("pos") or ""),
                "nfl": str(p.get("nfl") or "").upper(),
            }
            side_of[pid] = side
    if not starters:
        return None

    # Unique plays in real order. Rows are one per involved player; group
    # by (game_id, play_id) keeping every starter row for scoring, and
    # drop no-play / overturned tombstone rows (empty lines, flagged).
    grouped: Dict[tuple, dict] = {}
    for row in plays or []:
        if not isinstance(row, dict):
            continue
        if row.get("is_no_play"):
            continue
        pid = str(row.get("pid") or "")
        if pid not in starters:
            continue
        gid = str(row.get("game_id") or "")
        key = (gid, str(row.get("play_id") or row.get("seq") or ""))
        slot = grouped.get(key)
        if slot is None:
            slot = grouped[key] = {
                "game_id": gid,
                "seq": row.get("seq") or 0,
                "ts": row.get("_observed_ts") or 0,
                "quarter": row.get("quarter"),
                "clock": row.get("clock"),
                "text": str(row.get("play_text") or ""),
                "rows": [],
            }
        slot["rows"].append(row)
        if not slot["text"] and row.get("play_text"):
            slot["text"] = str(row.get("play_text"))
    unique = sorted(
        grouped.values(),
        key=lambda s: (float(s["ts"] or 0), s["game_id"], _seq_num(s["seq"])),
    )
    # A play with no usable timestamp or outside the Thu-Mon windows
    # cannot be placed honestly; drop it (its points still bank through
    # the surviving rows only if another row of the same play survives --
    # grouping is per play, so a dropped play drops whole). Windows are
    # game slots: a game takes the window of its FIRST play, so a long
    # 1 PM game never spills its fourth quarter into the 4 PM window.
    first_ts: Dict[str, float] = {}
    for slot in unique:
        if slot["ts"]:
            gid = slot["game_id"]
            if gid not in first_ts or float(slot["ts"]) < first_ts[gid]:
                first_ts[gid] = float(slot["ts"])
    # The Saturday window exists only when this matchup's captured
    # slate actually includes a Saturday game: it takes the window
    # after Thursday and shifts the Sunday/Monday windows by one, and
    # the series carries its own label list so the client draws (and
    # labels) exactly the axis these indices mean.
    has_sat = any(_is_saturday_ts(ts) for ts in first_ts.values())
    windows_labels = WINDOWS_SAT if has_sat else WINDOWS
    game_window = {gid: window_for_ts(ts, has_sat) for gid, ts in first_ts.items()}
    placed = []
    for slot in unique:
        w = game_window.get(slot["game_id"])
        if w is None:
            continue
        if live_clip and float(slot["ts"] or 0) > float(now_ts):
            # Not played yet at "now": a future window's plays (or a
            # future play inside the current window) must not draw.
            continue
        slot["window"] = w
        placed.append(slot)
    if not placed:
        return None
    placed = _merge_conversion_slots(placed)

    # Each starter's NFL game: from his own plays first, else from his
    # team's appearance in any captured game's id.
    game_of_pid: Dict[str, str] = {}
    team_game: Dict[str, str] = {}
    for slot in placed:
        for t in _game_teams(slot["game_id"]):
            team_game.setdefault(t, slot["game_id"])
        for row in slot["rows"]:
            game_of_pid.setdefault(str(row.get("pid") or ""), slot["game_id"])
    for pid, meta in starters.items():
        if pid not in game_of_pid and meta["nfl"] in team_game:
            game_of_pid[pid] = team_game[meta["nfl"]]

    # Injury-out events that can be placed honestly: the player is a
    # starter, his game is one of the captured games (so the sweep has
    # a started/final state for him), the observed ts lands in that
    # game's window, and (live) it is not in the future. Anything else
    # is dropped rather than misplaced.
    events: List[dict] = []
    for ev in injury_events or []:
        if not isinstance(ev, dict):
            continue
        pid = str(ev.get("pid") or "")
        if pid not in starters:
            continue
        gid = game_of_pid.get(pid)
        if gid is None or gid not in game_window:
            continue
        try:
            ts = float(ev.get("ts") or 0)
        except (TypeError, ValueError):
            continue
        if ts <= 0:
            continue
        if live_clip and ts > float(now_ts):
            continue
        events.append({"pid": pid, "ts": ts, "game_id": gid,
                       "window": game_window[gid]})
    events.sort(key=lambda e: e["ts"])

    # Last stream index per game (a game is final once its last play has
    # been processed).
    games: Dict[str, dict] = {}
    for i, slot in enumerate(placed):
        games.setdefault(slot["game_id"], {})["last_idx"] = i

    banked: Dict[str, float] = {pid: 0.0 for pid in starters}
    game_frac: Dict[str, float] = {}
    game_started: set = set()

    def _team_block(side: str, upto_idx: int) -> dict:
        rows = left_starters if side == "left" else right_starters
        out = []
        for p in rows or []:
            if not isinstance(p, dict):
                continue
            pid = str(p.get("pid") or "")
            if pid not in starters:
                continue
            out.append({
                "pid": pid,
                "name": starters[pid]["name"],
                "pos": starters[pid]["pos"],
                "nfl": starters[pid]["nfl"],
                "pts": round(banked[pid], 4),
            })
        return {"starters": out}

    def _status_frac(upto_idx: int):
        status: Dict[str, str] = {}
        fracs: Dict[str, float] = {}
        # A FINAL rebuild at its last captured play: every starter's
        # game is over, including a starter whose game produced no
        # captured play for him (he never enters game_of_pid and would
        # otherwise read not-started -- with his full projection still
        # pending -- at the exact point the series must end at the
        # official final: Kaedon, 2026-12-31).
        _force_final = is_final and upto_idx >= len(placed) - 1
        for pid in starters:
            gid = game_of_pid.get(pid)
            if _force_final:
                status[pid] = _m.STATUS_FINAL
            elif gid is None or gid not in game_started:
                status[pid] = _m.STATUS_NOT_STARTED
            elif games[gid]["last_idx"] <= upto_idx:
                status[pid] = _m.STATUS_FINAL
            else:
                status[pid] = _m.STATUS_IN_PROGRESS
                fracs[pid] = game_frac.get(gid, 1.0)
        return status, fracs

    # Ruled-out starters (injury_events): once an event's step is
    # processed, the player is in this set for every later recompute.
    out_pids: set = set()

    def _prob(upto_idx: int, baseline: bool = False) -> Optional[float]:
        status, fracs = _status_frac(upto_idx)
        extra = {}
        if out_pids:
            extra["injury_by_pid"] = {pid: "Out" for pid in out_pids}
        try:
            prob = win_prob_fn(
                _team_block("left", upto_idx), _team_block("right", upto_idx),
                status, proj_map,
                frac_lookup=lambda p: fracs.get(str((p or {}).get("pid") or "")),
                **extra,
            )
        except Exception:
            log.debug("win graph compute_win_prob failed", exc_info=True)
            return None
        try:
            prob = float(prob) if prob is not None else None
        except (TypeError, ValueError):
            return None
        if prob is None:
            return None
        if baseline or not _default_prob_fn:
            # The swing-attribution baseline prices a hypothetical
            # (this step's state applied, its points not yet banked):
            # a decided-looking state there is an artifact of the
            # step itself, so the override must not touch it -- it
            # would credit the play with the whole decided swing.
            return prob
        # Deterministic odds (Kaedon, 2026-12-31): once a side's every
        # starter is final in the sweep and that side has already been
        # outscored on BANKED points, the game is decided from this
        # point on -- the trailing side is 0% (mirror: 100%) even while
        # the other side still has players playing, and every later
        # point stays pinned because banked points never decrease.
        # A final-and-AHEAD side is not decided (the opponent can still
        # score), so no other state is snapped here. This also covers
        # both-sides-final: winner 1.0, loser 0.0, tie 0.5, exactly.
        _lb = sum(banked[p] for p in starters if side_of[p] == "left")
        _rb = sum(banked[p] for p in starters if side_of[p] == "right")
        _l_done = any(side_of[p] == "left" for p in starters) and all(
            status[p] == _m.STATUS_FINAL
            for p in starters if side_of[p] == "left")
        _r_done = any(side_of[p] == "right" for p in starters) and all(
            status[p] == _m.STATUS_FINAL
            for p in starters if side_of[p] == "right")
        if _l_done and _lb < _rb:
            return 0.0
        if _r_done and _rb < _lb:
            return 1.0
        if _l_done and _r_done:
            if _lb > _rb:
                return 1.0
            if _rb > _lb:
                return 0.0
            return 0.5
        return prob

    points: List[dict] = []
    pre = _prob(-1)
    if pre is None:
        return None
    points.append({
        "x": 0.0, "window": 0, "ts": None, "left_prob": pre,
        "left_pts": 0.0, "right_pts": 0.0, "swing": 0.0,
        "seq_no": -1, "key": None, "_key_info": None,
    })
    prev_prob = pre
    # Window time spans for in-window x placement.
    spans: Dict[int, tuple] = {}
    for slot in placed:
        w = slot["window"]
        ts = float(slot["ts"])
        lo, hi = spans.get(w, (ts, ts))
        spans[w] = (min(lo, ts), max(hi, ts))

    if live_clip:
        # Live span extension (Kaedon 2026-12-21): a span built only
        # from captured plays puts the newest play of the CURRENT
        # window at fx = 1.0 -- the window's right edge -- no matter
        # how much of its game is left. In the last window (Mon night,
        # no next window to stand empty) that edge IS the axis max:
        # the point's dot clipped half off the board, the window read
        # as finished from its first play, and the span re-stretched
        # on every poll as the max ts grew. Extend the current
        # window's hi out to its games' expected end instead: a game
        # whose latest captured play still has a fraction of its clock
        # left scales the captured span out by that fraction (a
        # mid-Q3 Monday point then sits ~60% across the window, where
        # the game clock says it is); a game with no readable clock
        # falls back to a regulation game's wall length from its first
        # play. Final series are untouched: their terminal point
        # belongs at the right edge.
        cur_w = window_for_ts(now_ts, has_sat)
        if cur_w is not None and cur_w in spans:
            lo, hi = spans[cur_w]
            last_slot: Dict[str, dict] = {}
            for slot in placed:
                if slot["window"] != cur_w:
                    continue
                gid = slot["game_id"]
                if gid not in last_slot or float(slot["ts"]) > float(
                    last_slot[gid]["ts"]
                ):
                    last_slot[gid] = slot
            ext = hi
            for gid, slot in last_slot.items():
                frac = game_frac_remaining(slot.get("quarter"), slot.get("clock"))
                if frac is not None and 0.0 < frac < 1.0 and hi > lo:
                    ext = max(ext, lo + (hi - lo) / (1.0 - frac))
                else:
                    ext = max(
                        ext,
                        float(first_ts.get(gid, lo)) + LIVE_GAME_WALL_SECONDS,
                    )
            if ext > hi:
                spans[cur_w] = (lo, ext)

    # Each placed play's axis x, computed once: an injury step emitted
    # just before a play clamps into the sweep interval ending at this
    # play's x (see _emit_injury_steps).
    slot_x: List[float] = []
    for slot in placed:
        w = slot["window"]
        lo, hi = spans[w]
        fx = 0.5 if hi <= lo else (float(slot["ts"]) - lo) / (hi - lo)
        slot_x.append(round(w + fx, 4))

    def _emit_injury_steps(upto_idx: int, before_ts: float,
                           next_x: Optional[float] = None) -> None:
        """Emit steps for pending injury events observed at or before
        ``before_ts`` whose player's game has started in the sweep.
        Events after the last captured play are never emitted: by
        then every captured game reads final in the sweep, the
        player's remaining is already zero, and a step would claim a
        swing that did not happen.

        Placement (Kaedon 2026-12-20, loop fix): the step's prob is
        computed from the sweep state AT EMISSION, so its honest axis
        position is where the sweep emits it -- between the previous
        point and the next play. The in-window fraction is only a
        first estimate: a mark observed after its game's last captured
        play (capture lag, a later poll) used to clamp to the window's
        right edge and land at the END of the point list with an early
        x and a late prob, and the client drew the line backwards to
        reach it (the lens/loop in Kaedon's screenshot). The step x is
        therefore clamped into [previous point x, next play x], so an
        injury step can never move the line backwards."""
        nonlocal prev_prob
        while events and events[0]["ts"] <= before_ts:
            ev = events[0]
            if ev["game_id"] not in game_started:
                break  # his game has not started yet in the sweep; defer
            events.pop(0)
            if ev["pid"] in out_pids:
                continue
            out_pids.add(ev["pid"])
            prob = _prob(upto_idx)
            if prob is None:
                continue
            w = ev["window"]
            lo, hi = spans[w]
            frac_x = 0.5 if hi <= lo else (ev["ts"] - lo) / (hi - lo)
            frac_x = max(0.0, min(1.0, frac_x))
            step_x = round(w + frac_x, 4)
            if points:
                prev_x = float(points[-1]["x"])
                if next_x is not None and float(next_x) >= prev_x:
                    # The sweep interval [prev point, next play] is
                    # itself in axis order: keep the step inside it.
                    step_x = min(max(step_x, prev_x), float(next_x))
                else:
                    # The next play itself sits behind the previous
                    # point (window-boundary interleave): the step
                    # still never goes backwards; the final sort in
                    # build_series restores full axis order.
                    step_x = max(step_x, prev_x)
            swing = prob - prev_prob
            points.append({
                "x": step_x,
                "window": w,
                "ts": ev["ts"],
                "left_prob": prob,
                "left_pts": round(sum(banked[p] for p in starters if side_of[p] == "left"), 2),
                "right_pts": round(sum(banked[p] for p in starters if side_of[p] == "right"), 2),
                "swing": swing,
                "seq_no": upto_idx,
                "key": None,
                # Key candidate (selected later only at >= KEY_MIN_SWING
                # like any play): the injured player is the hero, the
                # "side" is the team the swing BENEFITS, so the popover
                # delta lands on the right team; kind tells the client
                # to render "Ruled Out" without the points suffix.
                "_key_info": {
                    "pid": ev["pid"],
                    "name": starters[ev["pid"]]["name"],
                    "side": "right" if swing < 0 else "left",
                    "pts": 0.0,
                    "text": "Ruled Out",
                    "kind": "injury_out",
                },
            })
            prev_prob = prob

    for i, slot in enumerate(placed):
        _emit_injury_steps(i - 1, float(slot["ts"]), slot_x[i])
        gid = slot["game_id"]
        game_started.add(gid)
        frac = game_frac_remaining(slot.get("quarter"), slot.get("clock"))
        if frac is not None:
            game_frac[gid] = frac
        # Attribution baseline: probability with this step's game-state
        # updates (started/final flips, new clock fraction) applied but
        # BEFORE this play's points are banked. The point's swing is
        # measured from here, so state changes that merely coincide
        # with the play move the line without being credited to it.
        prob_state = _prob(i, baseline=True)
        # Score this play: bank each starter row's line; the key-play
        # hero is the starter who scored the most on the play.
        hero = None
        hero_row = None
        for row in slot["rows"]:
            pid = str(row.get("pid") or "")
            pts = _play_points(row.get("stat_line"), scoring, starters[pid]["pos"])
            banked[pid] += pts
            if pts > 0 and (hero is None or pts > hero["pts"]):
                hero_row = row
                hero = {
                    "pid": pid,
                    "name": starters[pid]["name"],
                    "side": side_of[pid],
                    "pts": round(pts, 2),
                    # Succinct label from the hero's own line; the raw
                    # booth text is only the fallback for a line that
                    # carries nothing classifiable.
                    "text": short_play_text(
                        row.get("stat_line"), bool(row.get("is_td"))
                    ) or slot["text"],
                }
        if hero is not None:
            # TD + conversion is one key play (Kaedon 2026-12-18): the
            # conversion rides UNDER the touchdown as secondary text,
            # never as the headline with the TD's points, and the
            # points are the sequence total (the hero's own rows in
            # this slot plus the conversion rows on his side).
            conv_text = slot.get("_conv_text") or ""
            if not conv_text and hero_row is not None:
                conv_text = _two_point_text(hero_row.get("stat_line"))
            if not conv_text:
                conv_text = _slot_conversion_text(slot)
            if conv_text and hero["text"] != conv_text:
                hero["sub_text"] = conv_text
                extra = 0.0
                for row in slot["rows"]:
                    if row is hero_row:
                        continue
                    rpid = str(row.get("pid") or "")
                    if side_of.get(rpid) != hero["side"]:
                        continue
                    if rpid != hero["pid"] and not _two_point_text(
                        row.get("stat_line")
                    ):
                        continue
                    extra += _play_points(
                        row.get("stat_line"), scoring, starters[rpid]["pos"]
                    )
                if extra:
                    hero["pts"] = round(hero["pts"] + extra, 2)
        prob = _prob(i)
        if prob is None:
            continue
        # Play-points-only swing (see prob_state above); the full
        # point-to-point delta is only the fallback when the baseline
        # recompute failed.
        swing = prob - prob_state if prob_state is not None else prob - prev_prob
        points.append({
            "x": slot_x[i],
            "window": slot["window"],
            "ts": float(slot["ts"]),
            "left_prob": prob,
            "left_pts": round(sum(banked[p] for p in starters if side_of[p] == "left"), 2),
            "right_pts": round(sum(banked[p] for p in starters if side_of[p] == "right"), 2),
            "swing": swing,
            "seq_no": i,
            "key": None,
            "_key_info": hero,
        })
        prev_prob = prob

    if len(points) < 2:
        return None
    # Final invariant (Kaedon 2026-12-20, loop fix): the returned
    # series is x-monotonic. Points are emitted in sweep (timestamp)
    # order, but a point's x is its GAME's window fraction, and
    # concurrent games in neighbouring windows can interleave a few
    # hundredths of a unit out of x order at a window boundary. A
    # stable sort by x restores axis order without inventing or
    # dropping any point (each point keeps its own computed prob and
    # banked totals). Swings are NOT recomputed against the displayed
    # neighbour here: a play's swing is its play-points-only delta
    # recorded during the sweep (state changes bundled into the
    # displayed jump must never be credited to the play), and an
    # injury step's swing is the isolated delta recorded at emission.
    # Key selection runs on those recorded swings below.
    # The sweep's final state (the official final prob/totals) is the
    # last point EMITTED, which after the sort is not necessarily the
    # last point by x: the terminal flat point below must hold the
    # sweep-final prob, not the max-x point's.
    sweep_last = points[-1]
    points.sort(key=lambda p: float(p["x"]))
    last = sweep_last
    if not live_clip:
        # Terminal flat point: the line holds to the right edge at the
        # final probability (the official final, since plays are the
        # corrected set). Live matchups get NO such point: carrying the
        # current probability flat across windows that have not happened
        # yet reads as a result for those windows (Kaedon 2026-12-17).
        points.append({
            "x": float(len(windows_labels)), "window": last["window"], "ts": last["ts"],
            "left_prob": last["left_prob"], "left_pts": last["left_pts"],
            "right_pts": last["right_pts"], "swing": 0.0,
            "seq_no": last["seq_no"], "key": None, "_key_info": None,
        })
    select_key_points(points)
    for p in points:
        p.pop("_key_info", None)
        p["left_prob"] = round(float(p["left_prob"]), 4)
        p["swing"] = round(float(p.get("swing") or 0.0), 4)
    if live_clip:
        elapsed = {0}
        elapsed.update(int(p["window"]) for p in points)
        cur_window = window_for_ts(now_ts, has_sat)
        if cur_window is not None:
            elapsed.add(int(cur_window))
        # The NEXT upcoming window rides along, empty (Kaedon
        # 2026-12-20: "if it's sun 1 pm, I wanna see the sun 4 pm
        # window but empty"): the client spans its axis across the
        # shown windows only, so elapsed play is no longer squeezed
        # into the left of a full-week axis, but the line still has
        # the next window's room standing ahead of it. Windows beyond
        # the next one are never shown; once Mon night is current
        # there is no next window and the shown span is the full week.
        nxt = max(elapsed) + 1
        if nxt < len(windows_labels):
            elapsed.add(nxt)
        elapsed_windows = sorted(elapsed)
    else:
        elapsed_windows = list(range(len(windows_labels)))
    return {
        "points": points,
        "live": bool(live_clip),
        "windows": windows_labels,
        "axis_units": len(windows_labels),
        "elapsed_windows": elapsed_windows,
        "current_x": round(float(points[-1]["x"]), 4),
    }


def _seq_num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return 0.0


def build_matchup_graph(
    *,
    season: Any,
    week: Any,
    left_starters: List[dict],
    right_starters: List[dict],
    proj_map: Dict[str, float],
    scoring_settings: Optional[dict],
    plays_fetcher: Optional[Callable] = None,
    now_ts: Optional[float] = None,
    is_final: bool = False,
    injury_events: Optional[List[dict]] = None,
) -> Optional[dict]:
    """Store-backed series: pull the starters' plays for the week and
    rebuild. None when nothing was captured. ``injury_events`` are
    sunday_drama injury-out marks ({pid, ts}) for this matchup."""
    pids = []
    for rows in (left_starters, right_starters):
        for p in rows or []:
            if isinstance(p, dict) and p.get("pid"):
                pids.append(str(p["pid"]))
    if not pids:
        return None
    if plays_fetcher is None:
        from utils.scorezone_store import get_plays_for_pids as plays_fetcher  # noqa: N806
    try:
        plays = plays_fetcher(int(season), pids, week=int(week)) or []
    except Exception:
        log.debug("win graph plays fetch failed", exc_info=True)
        return None
    return build_series(
        left_starters=left_starters, right_starters=right_starters,
        proj_map=proj_map, scoring_settings=scoring_settings, plays=plays,
        now_ts=now_ts, is_final=is_final, injury_events=injury_events,
    )
