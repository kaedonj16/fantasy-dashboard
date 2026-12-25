"""ScoreZone TD clip matcher: gate, storage, payload attach, real shapes.

Fixture captions are the REAL @NFL captions from the 2026-10-25 Rams at
Raiders backtest (plus the 2026-10-29 TNF Golden TD), with the real tweet
ids/timestamps wherever the backtest recovered them.
"""
from __future__ import annotations

import pytest

import utils.scorezone_clips as clips
import utils.scorezone_store as store

RAMS_GAME = "20261025_LAR@LV"
TNF_GAME = "20261029_CAR@GB"

PID_TO_NAME = {
    "stafford": "Matthew Stafford",
    "allen-d": "Davis Allen",
    "nacua": "Puka Nacua",
    "kyren": "Kyren Williams",
    "cousins": "Kirk Cousins",
    "tucker": "Tre Tucker",
    "jeanty": "Ashton Jeanty",
    "corum": "Blake Corum",
    "love": "Jordan Love",
    "golden": "Matthew Golden",
}


def _row(play_id, pid, stat, wallclock, quarter="", clock=""):
    return {
        "play_id": play_id, "pid": pid, "is_td": True,
        "stat_line": stat, "wallclock": wallclock,
        "quarter": quarter, "clock": clock, "team": "",
        "play_text": "", "seq": 0,
    }


def _rams_rows():
    return [
        _row("401", "stafford", {"pass_td": 1}, "2026-10-25T20:48:31Z", "1", "6:25"),
        _row("401", "allen-d", {"rec_td": 1}, "2026-10-25T20:48:31Z", "1", "6:25"),
        _row("402", "stafford", {"pass_td": 1}, "2026-10-25T21:13:42Z", "2", "10:01"),
        _row("402", "allen-d", {"rec_td": 1}, "2026-10-25T21:13:42Z", "2", "10:01"),
        _row("403", "stafford", {"pass_td": 1}, "2026-10-25T21:28:51Z", "2", "4:15"),
        _row("403", "nacua", {"rec_td": 1}, "2026-10-25T21:28:51Z", "2", "4:15"),
        _row("404", "kyren", {"rush_td": 1}, "2026-10-25T21:45:49Z", "2", "1:19"),
        _row("405", "cousins", {"pass_td": 1}, "2026-10-25T22:51:27Z", "4", "14:51"),
        _row("405", "tucker", {"rec_td": 1}, "2026-10-25T22:51:27Z", "4", "14:51"),
        _row("406", "cousins", {"pass_td": 1}, "2026-10-25T22:59:56Z", "4", "13:12"),
        _row("406", "jeanty", {"rec_td": 1}, "2026-10-25T22:59:56Z", "4", "13:12"),
        _row("407", "corum", {"rush_td": 1}, "2026-10-25T23:13:04Z", "4", "6:34"),
    ]


def _tnf_rows():
    return [
        _row("501", "love", {"pass_td": 1}, "2026-10-30T01:31:48Z", "2", "1:46"),
        _row("501", "golden", {"rec_td": 1}, "2026-10-30T01:31:48Z", "2", "1:46"),
    ]


def _wanted():
    return (
        clips.build_wanted_td_plays(
            RAMS_GAME, _rams_rows(), PID_TO_NAME, away="LAR", home="LV")
        + clips.build_wanted_td_plays(
            TNF_GAME, _tnf_rows(), PID_TO_NAME, away="CAR", home="GB")
    )


def _tweet(tid, text, created_at, author="NFL"):
    return {"id": tid, "text": text, "created_at": created_at, "author": author}


BACKTEST_TWEETS = [
    _tweet("t1", "Another TE touchdown on National Tight Ends Day. "
                 "Matthew Stafford connects with Davis Allen for a Rams TD!",
           "2026-10-25T20:50:10Z"),
    _tweet("t2", "Make that TWO touchdowns for Davis Allen on "
                 "National Tight Ends Day.", "2026-10-25T21:16:00Z"),
    _tweet("t3", "Puka Nacua adds six more to the board for the Rams.",
           "2026-10-25T21:30:40Z"),
    _tweet("2114474206234918976", "Kyren Williams extends the lead for the Rams.",
           "2026-10-25T21:48:30Z"),
    _tweet("2114490475415748672",
           "Tre Tucker with a smooth move on his way to the end zone.",
           "2026-10-25T22:53:09Z"),
    _tweet("2114492709000102117",
           "Kirk Cousins floats it to Ashton Jeanty for the TD.",
           "2026-10-25T23:02:02Z"),
    _tweet("2114496046902751503",
           "Blake Corum takes it into the end zone for 6.",
           "2026-10-25T23:15:18Z"),
    _tweet("2115980579091157136",
           "Jordan Love connects with Matthew Golden for the TD "
           "CARvsGB on Prime Video Stream on @NFLPlus https://t.co/NVabs2hOxv",
           "2026-10-30T01:34:18Z"),
]

EXPECTED = {
    "401": "t1", "402": "t2", "403": "t3",
    "404": "2114474206234918976", "405": "2114490475415748672",
    "406": "2114492709000102117", "407": "2114496046902751503",
    "501": "2115980579091157136",
}


# ---------------------------------------------------------------------------
# Wanted list + gate: the backtest plays all match
# ---------------------------------------------------------------------------

def test_wanted_plays_built_from_stored_rows():
    wanted = _wanted()
    assert {w["play_id"] for w in wanted} == set(EXPECTED)
    allen = next(w for w in wanted if w["play_id"] == "401")
    assert allen["scorers"] == ["Davis Allen"]
    assert allen["wallclock"] > 0
    assert "RamsNFL" in allen["accounts"] and "Raiders" in allen["accounts"]


def test_all_backtest_captions_match_their_plays():
    matches = clips.match_tweets(BACKTEST_TWEETS, _wanted())
    got = {m["play_id"]: m["tweet_id"] for m in matches}
    assert got == EXPECTED
    kyren = next(m for m in matches if m["play_id"] == "404")
    assert kyren["scorer"] == "Kyren Williams"
    assert kyren["tweet_url"] == (
        "https://x.com/NFL/status/2114474206234918976")


def test_second_allen_td_disambiguated_by_window():
    # The "TWO touchdowns" caption must land on the second Allen TD only.
    matches = clips.match_tweets([BACKTEST_TWEETS[1]], _wanted())
    assert [m["play_id"] for m in matches] == ["402"]


def test_team_account_tweet_matches():
    matches = clips.match_tweets(
        [_tweet("t9", "Puka Nacua adds six more to the board for the Rams.",
                "2026-10-25T21:30:40Z", author="RamsNFL")],
        _wanted(),
    )
    assert [m["play_id"] for m in matches] == ["403"]


# ---------------------------------------------------------------------------
# Gate negatives
# ---------------------------------------------------------------------------

def test_generic_caption_naming_nobody_does_not_match():
    matches = clips.match_tweets(
        [_tweet("n1", "What a finish in Las Vegas.", "2026-10-25T21:48:30Z")],
        _wanted(),
    )
    assert matches == []


def test_roundup_caption_rejected_even_when_it_names_the_scorer():
    matches = clips.match_tweets(
        [_tweet("n2", "Every touchdown from a wild one in Las Vegas: "
                      "Davis Allen, Kyren Williams and all the highlights.",
                "2026-10-25T21:48:30Z")],
        _wanted(),
    )
    assert matches == []


def test_tweet_outside_window_does_not_match():
    matches = clips.match_tweets(
        [_tweet("n3", "Kyren Williams extends the lead for the Rams.",
                "2026-10-25T22:10:49Z")],  # 25 minutes after the play
        _wanted(),
    )
    assert matches == []


def test_tweet_late_in_the_widened_window_matches():
    # Team accounts regularly post the clip 13-19 minutes after the
    # play; the old 12-minute window lost those plays forever
    # (Colts@Texans, 2026-11-19: 1 of 3 TDs matched).
    matches = clips.match_tweets(
        [_tweet("n3b", "Kyren Williams extends the lead for the Rams.",
                "2026-10-25T22:03:49Z")],  # 18 minutes after the play
        _wanted(),
    )
    assert len(matches) == 1


def test_unrelated_account_does_not_match():
    matches = clips.match_tweets(
        [_tweet("n4", "Kyren Williams extends the lead for the Rams.",
                "2026-10-25T21:48:30Z", author="AdamSchefter")],
        _wanted(),
    )
    assert matches == []


def _higgins_wanted():
    rows = [
        _row("h1", "burrow", {"pass_td": 1}, "2026-11-08T15:35:00Z", "2", "4:03"),
        _row("h1", "higgins", {"rec_td": 1}, "2026-11-08T15:35:00Z", "2", "4:03"),
    ]
    names = {"burrow": "Joe Burrow", "higgins": "Tee Higgins"}
    return clips.build_wanted_td_plays(
        "20261108_CIN@ATL", rows, names, away="CIN", home="ATL")


def test_fan_moment_caption_naming_scorer_does_not_match():
    # The real 2026-11-08 false positive: @NFL posted Higgins handing
    # the ball to a fan after his TD. Official account, landscape video,
    # inside the window, scorer named -- but the caption says nothing
    # about the play, so it must store nothing.
    fan = _tweet("2119454853554418046",
                 "Tee Higgins just made this @Bengals fan's day \U0001f979\n\n"
                 "CINvsATL on NFL Network\nStream on @NFLPlus",
                 "2026-11-08T15:39:00Z")
    assert clips.match_tweets([fan], _higgins_wanted()) == []


def test_celebration_caption_naming_scorer_does_not_match():
    cel = _tweet("c1", "Tee Higgins is celebrating in Berlin!",
                 "2026-11-08T15:37:00Z")
    assert clips.match_tweets([cel], _higgins_wanted()) == []


def test_real_play_caption_for_same_play_still_matches():
    real = _tweet("r1", "Joe Burrow finds Tee Higgins for a 4-yd TD!",
                  "2026-11-08T15:37:30Z")
    matches = clips.match_tweets([real], _higgins_wanted())
    assert [m["play_id"] for m in matches] == ["h1"]
    assert matches[0]["scorer"] == "Tee Higgins"


def test_play_signal_covers_backtest_and_rejects_surname_only():
    for tweet in BACKTEST_TWEETS:
        assert clips.has_play_signal(tweet["text"]), tweet["text"]
    assert not clips.has_play_signal(
        "Tee Higgins just made this @Bengals fan's day")
    assert not clips.has_play_signal("What a finish in Las Vegas.")


def _walker_wanted():
    # Real ESPN shape for the missed play: NYJ at KC, 2026-11-08,
    # Mahomes to Walker for 7 yards, TOUCHDOWN (play 401873045997,
    # wallclock 2026-11-08T18:41:37Z).
    rows = [
        _row("w1", "mahomes", {"pass_td": 1}, "2026-11-08T18:41:37Z", "2", "14:56"),
        _row("w1", "walker", {"rec_td": 1}, "2026-11-08T18:41:37Z", "2", "14:56"),
    ]
    names = {"mahomes": "Patrick Mahomes", "walker": "Kenneth Walker III"}
    return clips.build_wanted_td_plays(
        "20261108_NYJ@KC", rows, names, away="NYJ", home="KC")


def test_mention_only_caption_matches_the_td():
    # The real missed clip (@Chiefs, 2026-11-08, 83s after the play):
    # the caption names both players ONLY by @-mention and describes
    # the play in four words. "walker9" / "patrickmahomes" tokens must
    # still yield the surnames, and "THE SCORE" must count as a play
    # signal.
    tweet = _tweet(
        "2119501128110907874",
        "THE CATCH. THE SCORE.\n@PatrickMahomes x @Kenneth_Walker9",
        "2026-11-08T18:43:00Z", author="Chiefs")
    matches = clips.match_tweets([tweet], _walker_wanted())
    assert [m["play_id"] for m in matches] == ["w1"]
    assert matches[0]["author"] == "Chiefs"


def test_caption_tokens_split_mention_handles():
    tokens = clips._caption_tokens(
        "THE CATCH. THE SCORE. @PatrickMahomes x @Kenneth_Walker9")
    assert "walker" in tokens
    assert "mahomes" in tokens
    assert "kenneth" in tokens
    assert clips.has_play_signal("THE CATCH. THE SCORE.")


def _cin_wanted():
    # Real ESPN row shape for CIN@ATL, 2026-11-08: the passer row
    # carries pass_td, the receiver row rec_td.
    rows = [
        _row("c1", "burrow", {"pass_td": 1, "pass_yds": 47},
             "2026-11-08T14:48:32Z", "1", "8:49"),
        _row("c1", "chase", {"rec_td": 1},
             "2026-11-08T14:48:32Z", "1", "8:49"),
        _row("c2", "burrow", {"pass_td": 1},
             "2026-11-08T15:38:12Z", "2", "4:03"),
        _row("c2", "higgins", {"rec_td": 1},
             "2026-11-08T15:38:12Z", "2", "4:03"),
        _row("c3", "burrow", {"pass_td": 1},
             "2026-11-08T16:43:20Z", "3", "2:05"),
        _row("c3", "higgins", {"rec_td": 1},
             "2026-11-08T16:43:20Z", "3", "2:05"),
    ]
    names = {"burrow": "Joe Burrow", "chase": "Ja'Marr Chase",
             "higgins": "Tee Higgins"}
    return clips.build_wanted_td_plays(
        "20261108_CIN@ATL", rows, names, away="CIN", home="ATL")


def test_wanted_records_passer_separately_from_scorer():
    wanted = _cin_wanted()
    c1 = next(w for w in wanted if w["play_id"] == "c1")
    assert c1["scorers"] == ["Ja'Marr Chase"]
    assert c1["passers"] == ["Joe Burrow"]
    assert c1["name_surnames"] == {"chase", "burrow"}


def test_passer_plus_first_name_caption_matches_chase_td():
    # The real @NFL clip for the Chase TD: passer surname + the
    # receiver's first name only. The scorer never appears.
    tweet = _tweet(
        "2119442177151447295",
        "BURROW. JA'MARR. TOUCHDOWN. \n\n"
        "CINvsATL on NFL Network\nStream on @NFLPlus",
        "2026-11-08T14:49:27Z")
    matches = clips.match_tweets([tweet], _cin_wanted())
    assert [m["play_id"] for m in matches] == ["c1"]
    assert matches[0]["scorer"] == "Ja'Marr Chase"


def test_passer_caption_matches_higgins_first_td_and_fan_still_rejected():
    # The real @NFL clip for Higgins' first TD, posted 32s BEFORE the
    # fan tweet that won the live match: "Burrow finds Tee in the end
    # zone" names the passer and a first name, never "Higgins".
    real = _tweet(
        "2119454721022820630",
        "Burrow finds Tee in the end zone and the @Bengals offense "
        "is rolling in Madrid.\n\n"
        "CINvsATL on NFL Network\nStream on @NFLPlus",
        "2026-11-08T15:39:17Z")
    matches = clips.match_tweets([real], _cin_wanted())
    assert [m["play_id"] for m in matches] == ["c2"]
    assert matches[0]["scorer"] == "Tee Higgins"
    fan = _tweet(
        "2119454853554418046",
        "Tee Higgins just made this @Bengals fan's day \U0001f979\n\n"
        "CINvsATL on NFL Network\nStream on @NFLPlus",
        "2026-11-08T15:39:49Z")
    assert clips.match_tweets([fan], _cin_wanted()) == []


def test_fused_handle_surname_suffix_matches_higgins_second_td():
    # "@teehiggins5" tokenizes to "teehiggins": no split point, but
    # the token ends with the surname.
    tweet = _tweet(
        "2119471041332293699",
        "Second touchdown of the day for @teehiggins5 \n\n"
        "CINvsATL on NFL Network\nStream on @NFLPlus",
        "2026-11-08T16:44:08Z")
    matches = clips.match_tweets([tweet], _cin_wanted())
    assert [m["play_id"] for m in matches] == ["c3"]
    assert matches[0]["scorer"] == "Tee Higgins"
    # The companion post has the handle but no play signal: rejected.
    vague = _tweet(
        "2119471271754805308",
        "Perfect execution from @JoeyB and @teehiggins5 \n\n"
        "CINvsATL on NFL Network\nStream on @NFLPlus",
        "2026-11-08T16:45:03Z")
    assert clips.match_tweets([vague], _cin_wanted()) == []


def test_surname_suffix_rule_needs_four_chars():
    assert clips._surname_in_tokens("higgins", {"teehiggins"})
    assert clips._surname_in_tokens("higgins", {"higgins"})
    assert not clips._surname_in_tokens("lee", {"ashlee"})
    assert not clips._surname_in_tokens("higgins", {"higgin"})
    assert not clips._surname_in_tokens("", {"higgins"})


def test_passer_only_caption_ambiguous_between_his_two_tds():
    rows = [
        _row("a1", "burrow", {"pass_td": 1}, "2026-11-08T15:00:00Z"),
        _row("a1", "chase", {"rec_td": 1}, "2026-11-08T15:00:00Z"),
        _row("a2", "burrow", {"pass_td": 1}, "2026-11-08T15:05:00Z"),
        _row("a2", "higgins", {"rec_td": 1}, "2026-11-08T15:05:00Z"),
    ]
    names = {"burrow": "Joe Burrow", "chase": "Ja'Marr Chase",
             "higgins": "Tee Higgins"}
    wanted = clips.build_wanted_td_plays(
        "20261108_CIN@ATL", rows, names, away="CIN", home="ATL")
    vague = _tweet("v1", "Burrow with another touchdown pass!",
                   "2026-11-08T15:06:00Z")
    assert clips.match_tweets([vague], wanted) == []
    # Naming the scorer as well breaks the tie toward his play, even
    # though the passer alone also fits the earlier play.
    specific = _tweet("s1", "Burrow finds Higgins for the touchdown!",
                      "2026-11-08T15:06:00Z")
    matches = clips.match_tweets([specific], wanted)
    assert [m["play_id"] for m in matches] == ["a2"]


def _nrow(play_id, pid, stat, wallclock, text=""):
    """A non-TD stored row (same shape as _row, is_td False)."""
    r = _row(play_id, pid, stat, wallclock)
    r["is_td"] = False
    r["play_text"] = text
    return r


_NAMES_EXT = {"burrow": "Joe Burrow", "chase": "Ja'Marr Chase",
              "higgins": "Tee Higgins", "bijan": "Bijan Robinson"}


def test_wanted_includes_big_gain_and_turnover_plays():
    rows = [
        # 47-yd completion, no TD: big gain, receiver featured.
        _nrow("g1", "burrow", {"pass_yds": 47}, "2026-11-08T15:00:00Z"),
        _nrow("g1", "chase", {"rec_yds": 47}, "2026-11-08T15:00:00Z"),
        # 52-yd run: big gain, rusher featured.
        _nrow("g2", "bijan", {"rush_yds": 52}, "2026-11-08T15:10:00Z"),
        # 39-yd gain: below the big-gain bar, so not a highlight kind --
        # but still wanted as an ordinary play (any clipped play is a
        # Moment now), with the receiver featured and the passer noted.
        _nrow("g3", "burrow", {"pass_yds": 39}, "2026-11-08T15:20:00Z"),
        _nrow("g3", "higgins", {"rec_yds": 39}, "2026-11-08T15:20:00Z"),
        # Interception: turnover, the QB is the featured name.
        _nrow("g4", "burrow", {"pass_att": 1, "int": 1},
              "2026-11-08T15:30:00Z", "Burrow pass intercepted"),
        _nrow("g4", "chase", {"targets": 1}, "2026-11-08T15:30:00Z",
              "Burrow pass intercepted"),
        # Fumble lost on a short run: turnover, carrier featured.
        _nrow("g5", "bijan", {"rush_yds": 12, "fum_lost": 1},
              "2026-11-08T15:40:00Z", "Robinson fumbles, recovered"),
        # A 47-yd TD is a TD, wanted once, as a TD.
        _row("g6", "burrow", {"pass_td": 1, "pass_yds": 47},
             "2026-11-08T15:50:00Z"),
        _row("g6", "chase", {"rec_td": 1, "rec_yds": 47},
             "2026-11-08T15:50:00Z"),
        # A 47-yd catch that ends in a lost fumble: turnover wins
        # over big_gain (the Moments priority).
        _nrow("g7", "burrow", {"pass_yds": 47}, "2026-11-08T16:00:00Z"),
        _nrow("g7", "chase", {"rec_yds": 47, "fum_lost": 1},
              "2026-11-08T16:00:00Z", "Chase fumbles after the catch"),
    ]
    wanted = clips.build_wanted_plays(
        "20261108_CIN@ATL", rows, _NAMES_EXT, away="CIN", home="ATL")
    by_id = {w["play_id"]: w for w in wanted}
    assert set(by_id) == {"g1", "g2", "g3", "g4", "g5", "g6", "g7"}
    assert by_id["g3"]["kind"] == "play"
    assert by_id["g3"]["scorers"] == ["Tee Higgins"]
    assert by_id["g3"]["passers"] == ["Joe Burrow"]
    assert by_id["g1"]["kind"] == "big_gain"
    assert by_id["g1"]["scorers"] == ["Ja'Marr Chase"]
    assert by_id["g1"]["passers"] == ["Joe Burrow"]
    assert by_id["g2"]["kind"] == "big_gain"
    assert by_id["g2"]["scorers"] == ["Bijan Robinson"]
    assert by_id["g4"]["kind"] == "turnover"
    assert by_id["g4"]["scorers"] == ["Joe Burrow"]
    assert by_id["g5"]["kind"] == "turnover"
    assert by_id["g5"]["scorers"] == ["Bijan Robinson"]
    assert by_id["g6"]["kind"] == "td"
    assert by_id["g7"]["kind"] == "turnover"
    assert by_id["g7"]["scorers"] == ["Ja'Marr Chase"]
    # The TD-only wrapper still returns TDs alone.
    td_only = clips.build_wanted_td_plays(
        "20261108_CIN@ATL", rows, _NAMES_EXT, away="CIN", home="ATL")
    assert [w["play_id"] for w in td_only] == ["g6"]


def test_big_gain_and_turnover_captions_match():
    rows = [
        _nrow("g1", "burrow", {"pass_yds": 47}, "2026-11-08T15:00:00Z"),
        _nrow("g1", "chase", {"rec_yds": 47}, "2026-11-08T15:00:00Z"),
        _nrow("g4", "burrow", {"pass_att": 1, "int": 1},
              "2026-11-08T15:30:00Z", "Burrow pass intercepted"),
        _nrow("g5", "bijan", {"rush_yds": 12, "fum_lost": 1},
              "2026-11-08T15:40:00Z", "Robinson fumbles, recovered"),
    ]
    wanted = clips.build_wanted_plays(
        "20261108_CIN@ATL", rows, _NAMES_EXT, away="CIN", home="ATL")
    gain = _tweet("bg1", "Burrow finds Chase for 47 yards and a huge gain!",
                  "2026-11-08T15:01:00Z")
    pick = _tweet("to1", "Joe Burrow is intercepted!",
                  "2026-11-08T15:30:45Z")
    fumble = _tweet("to2", "Bijan Robinson fumbles and Cincinnati recovers!",
                    "2026-11-08T15:40:30Z")
    matches = clips.match_tweets([gain, pick, fumble], wanted)
    by_play = {m["play_id"]: m for m in matches}
    assert set(by_play) == {"g1", "g4", "g5"}
    assert by_play["g1"]["scorer"] == "Ja'Marr Chase"
    assert by_play["g4"]["scorer"] == "Joe Burrow"
    assert by_play["g5"]["scorer"] == "Bijan Robinson"


# ---------------------------------------------------------------------------
# Ordinary plays: any clipped play is a Moment (Kaedon, 2026-11-30)
# ---------------------------------------------------------------------------

def test_ordinary_play_caption_matches_and_stamps(fake_clips_db):
    # A routine 12-yard catch: no TD, no turnover, well under the 40+
    # big-gain bar. It is wanted as kind="play", and an official caption
    # describing it (yardage line = play signal) claims it.
    rows = [
        _nrow("p1", "burrow", {"pass_yds": 12}, "2026-11-08T15:00:00Z"),
        _nrow("p1", "higgins", {"rec_yds": 12}, "2026-11-08T15:00:00Z"),
    ]
    wanted = clips.build_wanted_plays(
        "20261108_CIN@ATL", rows, _NAMES_EXT, away="CIN", home="ATL")
    assert len(wanted) == 1
    assert wanted[0]["kind"] == "play"
    assert wanted[0]["scorers"] == ["Tee Higgins"]
    assert wanted[0]["passers"] == ["Joe Burrow"]
    tweet = dict(
        _tweet("op1", "Burrow finds Higgins for 12 yards and a first down.",
               "2026-11-08T15:01:30Z"),
        video_url="https://video.twimg.com/amplify_video/12/vid/avc1/1280x720/c.mp4",
        poster_url="https://pbs.twimg.com/amplify_video_thumb/c.jpg",
    )
    matches = clips.match_tweets([tweet], wanted)
    assert [m["play_id"] for m in matches] == ["p1"]
    assert matches[0]["scorer"] == "Tee Higgins"
    # The matched clip stamps onto the play's rows, which is what puts
    # the play in the Moments rail.
    clip = matches[0]
    assert store.upsert_play_clip(2026, clip["game_id"], clip["play_id"], clip)
    clips_map = store.get_play_clips(2026, ["20261108_CIN@ATL"])
    plays_by_game = {"20261108_CIN@ATL": [
        {"play_id": "p1", "pid": "higgins"},
        {"play_id": "p1", "pid": "burrow"},
        {"play_id": "p9", "pid": "higgins"},
    ]}
    n = store.attach_clips_to_plays(plays_by_game, clips_map)
    assert n == 2
    assert plays_by_game["20261108_CIN@ATL"][0]["clip_video_url"]
    assert "clip_tweet_id" not in plays_by_game["20261108_CIN@ATL"][2]


def test_highlight_match_not_blocked_by_ordinary_play_same_player():
    # Higgins catches a TD and, three minutes later, a routine 8-yard
    # pass. The TD caption lands inside BOTH windows. Before the tiered
    # gate, widening the wanted list would have made that caption
    # ambiguous (two Higgins plays) and stored nothing; the highlight
    # tier is consulted first, so the TD still wins outright.
    rows = [
        _row("t1", "burrow", {"pass_td": 1, "pass_yds": 20},
             "2026-11-08T15:00:00Z"),
        _row("t1", "higgins", {"rec_td": 1, "rec_yds": 20},
             "2026-11-08T15:00:00Z"),
        _nrow("p1", "burrow", {"pass_yds": 8}, "2026-11-08T15:03:00Z"),
        _nrow("p1", "higgins", {"rec_yds": 8}, "2026-11-08T15:03:00Z"),
    ]
    wanted = clips.build_wanted_plays(
        "20261108_CIN@ATL", rows, _NAMES_EXT, away="CIN", home="ATL")
    assert {w["play_id"] for w in wanted} == {"t1", "p1"}
    tweet = _tweet("td1", "Burrow finds Higgins for the touchdown!",
                   "2026-11-08T15:05:00Z")
    matches = clips.match_tweets([tweet], wanted)
    assert [m["play_id"] for m in matches] == ["t1"]


# ---------------------------------------------------------------------------
# Duplicate TD clips: the second account's copy must not downgrade
# (DET vs TEN, 2026-12-13: St. Brown's 16-yard catch seconds before
# his 3-yard TD claimed the @Lions copy of the TD clip @NFL's post
# had already claimed for the TD)
# ---------------------------------------------------------------------------

_DET_NAMES = {"goff": "Jared Goff", "amon": "Amon-Ra St. Brown",
              "gibbs": "Jahmyr Gibbs"}
_DET_GAME = "20261213_TEN@DET"


def _det_rows():
    return [
        # 16-yard catch on 3rd & 14, down to the TEN 3: ordinary play.
        _nrow("p16", "goff", {"pass_yds": 16}, "2026-12-13T18:53:00Z"),
        _nrow("p16", "amon", {"rec_yds": 16}, "2026-12-13T18:53:00Z"),
        # 3-yard TD on the next snap, ~40 real seconds later.
        _row("td3", "goff", {"pass_td": 1, "pass_yds": 3},
             "2026-12-13T18:53:40Z"),
        _row("td3", "amon", {"rec_td": 1, "rec_yds": 3},
             "2026-12-13T18:53:40Z"),
    ]


def _det_wanted():
    return clips.build_wanted_plays(
        _DET_GAME, _det_rows(), _DET_NAMES, away="TEN", home="DET")


def test_td_signal_subset_excludes_ordinary_signals():
    assert clips.has_td_signal("Goff finds St. Brown for the touchdown!")
    assert clips.has_td_signal("AMON-RA ST. BROWN. TOUCHDOWN.")
    assert clips.has_td_signal("St. Brown takes it in for the score")
    assert clips.has_td_signal("St. Brown adds six more to the board")
    # Ordinary / big-gain signals are NOT TD signals.
    assert not clips.has_td_signal("Goff finds St. Brown for 16 yards")
    assert not clips.has_td_signal("A huge gain for St. Brown")
    assert not clips.has_td_signal("Goff connects with St. Brown")
    assert not clips.has_td_signal("St. Brown hauls in the jump ball")


def test_duplicate_td_tweets_two_accounts_only_td_gets_clip():
    wanted = _det_wanted()
    assert {w["play_id"]: w["kind"] for w in wanted} == {
        "p16": "play", "td3": "td"}
    nfl = _tweet("dup1", "Jared Goff finds Amon-Ra St. Brown for the "
                         "touchdown!", "2026-12-13T18:55:40Z",
                 author="NFL")
    lions = _tweet("dup2", "AMON-RA ST. BROWN. TOUCHDOWN.",
                   "2026-12-13T18:57:40Z", author="Lions")
    matches = clips.match_tweets([nfl, lions], wanted)
    # Exactly one clip, on the TD, from whichever account posted first;
    # the second account's copy of the same TD video is stored nowhere.
    assert [(m["play_id"], m["tweet_id"]) for m in matches] == [
        ("td3", "dup1")]
    # Input order does not matter (the matcher sorts by timestamp):
    # the earlier post claims the TD, the later duplicate is skipped.
    matches = clips.match_tweets([lions, nfl], wanted)
    assert [(m["play_id"], m["tweet_id"]) for m in matches] == [
        ("td3", "dup1")]


def test_td_caption_never_claimed_by_ordinary_play_alone():
    # The TD-signal guard on its own (no blocker involved): with only
    # the 16-yard catch wanted, a TD caption fits its scorer and window
    # exactly, and still must not land on it.
    wanted = [w for w in _det_wanted() if w["play_id"] == "p16"]
    tweet = _tweet("dup3", "Jared Goff finds Amon-Ra St. Brown for the "
                           "touchdown!", "2026-12-13T18:55:40Z")
    assert clips.match_tweets([tweet], wanted) == []


def test_td_caption_never_claimed_by_big_gain():
    # Same guard, highlight tier: a 47-yard Chase catch is a big gain,
    # not a TD, so a TD caption naming him cannot be its clip.
    rows = [
        _nrow("g1", "burrow", {"pass_yds": 47}, "2026-11-08T15:00:00Z"),
        _nrow("g1", "chase", {"rec_yds": 47}, "2026-11-08T15:00:00Z"),
    ]
    wanted = clips.build_wanted_plays(
        "20261108_CIN@ATL", rows, _NAMES_EXT, away="CIN", home="ATL")
    assert wanted[0]["kind"] == "big_gain"
    tweet = _tweet("bgtd", "Burrow finds Chase for the touchdown!",
                   "2026-11-08T15:01:00Z")
    assert clips.match_tweets([tweet], wanted) == []


def test_clipped_td_blocker_stops_duplicate_cross_pass():
    # Cross-pass shape: the TD was clipped in an earlier pass, so it is
    # no longer wanted; it arrives as a blocker. The other account's
    # duplicate TD tweet must not fall through to the 16-yard catch.
    wanted_all = _det_wanted()
    ordinary = [w for w in wanted_all if w["play_id"] == "p16"]
    td = [w for w in wanted_all if w["play_id"] == "td3"]
    dup = _tweet("dup4", "AMON-RA ST. BROWN. TOUCHDOWN.",
                 "2026-12-13T18:57:40Z", author="Lions")
    assert clips.match_tweets([dup], ordinary, blockers=td) == []
    # The flagged-entry form behaves identically.
    flagged = ordinary + [dict(td[0], blocker=True)]
    assert clips.match_tweets([dup], flagged) == []


def test_blocker_does_not_suppress_a_different_highlight():
    # A clipped St. Brown TD must not suppress a tweet that genuinely
    # belongs to another claimable highlight in the same game.
    rows = _det_rows() + [
        _row("td9", "gibbs", {"rush_td": 1, "rush_yds": 9},
             "2026-12-13T18:54:10Z"),
    ]
    wanted_all = clips.build_wanted_plays(
        _DET_GAME, rows, _DET_NAMES, away="TEN", home="DET")
    blockers = [w for w in wanted_all if w["play_id"] == "td3"]
    claimable = [w for w in wanted_all if w["play_id"] == "td9"]
    tweet = _tweet("oth1", "Jahmyr Gibbs takes it in for the touchdown!",
                   "2026-12-13T18:55:00Z", author="Lions")
    matches = clips.match_tweets([tweet], claimable, blockers=blockers)
    assert [(m["play_id"], m["tweet_id"]) for m in matches] == [
        ("td9", "oth1")]


def test_genuine_ordinary_clip_still_matches():
    # The guard did not kill legitimate ordinary matches: a yardage
    # caption for the 16-yard catch itself (no TD signal) still claims
    # the ordinary play.
    wanted = [w for w in _det_wanted() if w["play_id"] == "p16"]
    tweet = _tweet("op16", "Goff finds St. Brown for 16 yards on "
                           "third down.", "2026-12-13T18:54:30Z")
    assert not clips.has_td_signal(tweet["text"])
    matches = clips.match_tweets([tweet], wanted)
    assert [(m["play_id"], m["tweet_id"]) for m in matches] == [
        ("p16", "op16")]
    assert matches[0]["scorer"] == "Amon-Ra St. Brown"


def test_two_ordinary_plays_same_player_stay_ambiguous():
    # The exactly-one rule is unchanged for ordinary plays: two routine
    # Higgins catches inside one window, a caption naming him fits both,
    # so nothing is stored (precision over coverage, same as TDs).
    rows = [
        _nrow("p1", "burrow", {"pass_yds": 8}, "2026-11-08T15:00:00Z"),
        _nrow("p1", "higgins", {"rec_yds": 8}, "2026-11-08T15:00:00Z"),
        _nrow("p2", "burrow", {"pass_yds": 15}, "2026-11-08T15:04:00Z"),
        _nrow("p2", "higgins", {"rec_yds": 15}, "2026-11-08T15:04:00Z"),
    ]
    wanted = clips.build_wanted_plays(
        "20261108_CIN@ATL", rows, _NAMES_EXT, away="CIN", home="ATL")
    assert len(wanted) == 2
    # The caption carries a real play signal (a yardage line) and names
    # Higgins, so it reaches the candidate gate -- and fits both plays.
    tweet = _tweet("op2", "Tee Higgins hauls it in for 15 yards!",
                   "2026-11-08T15:06:00Z")
    assert clips.has_play_signal(tweet["text"])
    assert clips.match_tweets([tweet], wanted) == []


def test_play_signal_covers_ordinary_yardage_captions():
    # Ordinary-play captions carry the same play signals as highlight
    # captions (a yardage line, "finds X for ..."); hype alone is not
    # a signal, for ordinary plays exactly as for TDs.
    assert clips.has_play_signal("Burrow finds Higgins for 12 yards")
    assert not clips.has_play_signal("Tee Higgins is that dude")


def test_play_signal_big_gain_and_turnover_shapes():
    assert clips.has_play_signal("Chase goes for 47 yards")
    assert clips.has_play_signal("HUGE GAIN for the Bengals")
    assert clips.has_play_signal("Burrow is intercepted")
    assert clips.has_play_signal("Robinson fumbles it away")
    assert clips.has_play_signal("An explosive play from Bijan")
    # Name + hype with no play description is still not a signal.
    assert not clips.has_play_signal(
        "Bijan Robinson is having a huge day at the Bernabeu")


def test_caption_naming_other_scorer_outside_his_window_does_not_match():
    # Tucker's real caption text, posted during Kyren's window: Tucker's own
    # play is hours from its window, and Kyren is not named. No match.
    matches = clips.match_tweets(
        [_tweet("n5", "Tre Tucker with a smooth move on his way to the end zone.",
                "2026-10-25T21:48:30Z")],
        _wanted(),
    )
    assert matches == []


def test_surname_suffix_and_punctuation_normalization():
    assert clips.surname_of("Davis Allen Jr.") == "allen"
    assert clips.surname_of("Marvin Harrison Jr") == "harrison"
    assert clips.surname_of("Amon-Ra St. Brown") == "brown"
    assert clips.surname_of("Jaxon Smith-Njigba") == "njigba"


# ---------------------------------------------------------------------------
# Storage: idempotent upsert + reads, via a fake psycopg connection
# ---------------------------------------------------------------------------

class _Res:
    def __init__(self, rows):
        self._rows = rows

    def fetchone(self):
        return self._rows[0] if self._rows else None

    def fetchall(self):
        return self._rows


class _FakeClipConn:
    """In-memory redzone_play_clips: enforces the (season, game, play) key."""

    def __init__(self):
        self.table = {}
        self.info = None

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def commit(self):
        pass

    def execute(self, sql, params=None):
        if "DELETE FROM redzone_play_clips" in sql:
            season, ids = params[0], set(params[1])
            doomed = [k for k, row in self.table.items()
                      if k[0] == season and row["tweet_id"] in ids]
            for k in doomed:
                del self.table[k]
            return _Res([{"play_id": k[2]} for k in doomed])
        if "SELECT video_url FROM redzone_play_clips" in sql:
            key = (params[0], params[1], params[2])
            row = self.table.get(key)
            return _Res([(row["video_url"],)] if row else [])
        if "INSERT INTO redzone_play_clips" in sql:
            key = (params[0], params[1], params[2])
            if key in self.table:
                return _Res([])
            self.table[key] = {
                "game_id": params[1], "play_id": params[2],
                "tweet_id": params[3], "tweet_url": params[4],
                "author": params[5], "scorer": params[6], "ts": 1761438000.0,
                "video_url": params[9] if len(params) > 9 else "",
                "poster_url": params[10] if len(params) > 10 else "",
            }
            return _Res([{"play_id": params[2]}])
        if "UPDATE redzone_play_clips" in sql:
            if "replace-graphic" in sql:
                key = (params[8], params[9], params[10])
                row = self.table.get(key)
                if row is not None and row.get("video_url"):
                    row.update({
                        "video_url": params[0], "poster_url": params[1],
                        "tweet_id": params[2], "tweet_url": params[3],
                        "author": params[4], "scorer": params[5],
                    })
                    return _Res([{"play_id": params[10]}])
                return _Res([])
            key = (params[2], params[3], params[4])
            row = self.table.get(key)
            if row is not None and not row.get("video_url"):
                row["video_url"] = params[0]
                row["poster_url"] = params[1]
                return _Res([{"play_id": params[4]}])
            return _Res([])
        if "FROM redzone_play_clips" in sql:
            gids = set(params[1])
            return _Res([
                dict(row) for row in self.table.values()
                if row["game_id"] in gids
            ])
        return _Res([])


@pytest.fixture
def fake_clips_db(monkeypatch):
    conn = _FakeClipConn()
    monkeypatch.setattr(
        "dashboard_services.db.get_conn", lambda: conn)
    store._ENSURED_CLIP_TABLES.clear()
    return conn


def test_clip_upsert_is_idempotent_and_first_match_wins(fake_clips_db):
    clip = {"tweet_id": "111", "tweet_url": "https://x.com/NFL/status/111",
            "author": "NFL", "scorer": "Kyren Williams", "tweet_ts": 1761438000.0}
    assert store.upsert_play_clip(2026, RAMS_GAME, "404", clip) is True
    other = dict(clip, tweet_id="222", tweet_url="https://x.com/NFL/status/222")
    assert store.upsert_play_clip(2026, RAMS_GAME, "404", other) is False
    got = store.get_play_clips(2026, [RAMS_GAME])
    assert got[(RAMS_GAME, "404")]["tweet_id"] == "111"


def test_clip_upsert_fills_media_on_existing_row(fake_clips_db):
    clip = {"tweet_id": "111", "tweet_url": "https://x.com/NFL/status/111",
            "author": "NFL", "scorer": "Kyren Williams", "tweet_ts": 1761438000.0}
    assert store.upsert_play_clip(2026, RAMS_GAME, "404", clip) is True
    assert store.get_play_clips(2026, [RAMS_GAME])[(RAMS_GAME, "404")]["video_url"] == ""
    with_media = dict(
        clip,
        video_url="https://video.twimg.com/amplify_video/1/vid/avc1/1280x720/x.mp4",
        poster_url="https://pbs.twimg.com/amplify_video_thumb/1/img/x.jpg",
    )
    # Same play, media arrives later (backfill re-run): fills, and the
    # tweet identity still cannot change.
    assert store.upsert_play_clip(2026, RAMS_GAME, "404", with_media) is True
    got = store.get_play_clips(2026, [RAMS_GAME])[(RAMS_GAME, "404")]
    assert got["tweet_id"] == "111"
    assert got["video_url"].endswith("1280x720/x.mp4")
    assert got["poster_url"].endswith("img/x.jpg")
    # Once media is filled, further upserts are no-ops again.
    assert store.upsert_play_clip(2026, RAMS_GAME, "404", with_media) is False


def test_delete_play_clips_by_tweet_evicts_only_that_tweet(fake_clips_db):
    base = {"tweet_url": "https://x.com/NFL/status/111", "author": "NFL",
            "scorer": "Kyren Williams", "tweet_ts": 1761438000.0,
            "video_url": "https://video.twimg.com/amplify_video/1/vid/avc1/1280x720/a.mp4"}
    assert store.upsert_play_clip(2026, RAMS_GAME, "404",
                                  dict(base, tweet_id="111")) is True
    assert store.upsert_play_clip(2026, RAMS_GAME, "405",
                                  dict(base, tweet_id="222")) is True
    assert store.delete_play_clips_by_tweet(2026, ["111"]) == 1
    got = store.get_play_clips(2026, [RAMS_GAME])
    assert (RAMS_GAME, "404") not in got
    assert got[(RAMS_GAME, "405")]["tweet_id"] == "222"
    # Unknown ids and empty input delete nothing.
    assert store.delete_play_clips_by_tweet(2026, ["999"]) == 0
    assert store.delete_play_clips_by_tweet(2026, []) == 0


# Real response shape captured from GET /2/tweets/:id with media
# expansions on an @NFL TD post (2026-11-01): one video, HLS + 4 MP4s.
_MEDIA_PAYLOAD = {
    "data": [{
        "id": "900", "text": "Flournoy TD", "created_at": "2026-11-01T19:01:00Z",
        "attachments": {"media_keys": ["16_1"]},
    }],
    "includes": {"media": [{
        "media_key": "16_1", "type": "video",
        "preview_image_url": "https://pbs.twimg.com/amplify_video_thumb/1/img/p.jpg",
        "variants": [
            {"content_type": "application/x-mpegURL", "url": "https://video.twimg.com/x/pl.m3u8"},
            {"bit_rate": 256000, "content_type": "video/mp4", "url": "https://video.twimg.com/x/480x270/a.mp4"},
            {"bit_rate": 2176000, "content_type": "video/mp4", "url": "https://video.twimg.com/x/1280x720/b.mp4"},
            {"bit_rate": 10368000, "content_type": "video/mp4", "url": "https://video.twimg.com/x/1920x1080/c.mp4"},
            {"bit_rate": 832000, "content_type": "video/mp4", "url": "https://video.twimg.com/x/640x360/d.mp4"},
        ],
    }]},
}


def test_fetcher_extracts_phone_sized_mp4_and_poster():
    def _http(url, params, bearer):
        if "/users/by/username/" in url:
            return {"data": {"id": "44196397"}}
        assert params["expansions"] == "attachments.media_keys"
        return _MEDIA_PAYLOAD

    fetcher = clips.XClipFetcher("test-bearer", http_get=_http)
    out = fetcher.user_tweets("NFL")
    assert len(out) == 1
    # Largest MP4 at or under the 2.5 Mbps cap: the 720p variant.
    assert out[0]["video_url"] == "https://video.twimg.com/x/1280x720/b.mp4"
    assert out[0]["poster_url"] == "https://pbs.twimg.com/amplify_video_thumb/1/img/p.jpg"


def test_match_output_carries_media():
    tweets = [dict(BACKTEST_TWEETS[0], video_url="https://video.twimg.com/v.mp4",
                   poster_url="https://pbs.twimg.com/p.jpg")]
    matches = clips.match_tweets(tweets, _wanted())
    assert matches
    assert matches[0]["video_url"] == "https://video.twimg.com/v.mp4"
    assert matches[0]["poster_url"] == "https://pbs.twimg.com/p.jpg"


def test_attach_helpers_stamp_matched_plays_of_any_highlight_kind(
        fake_clips_db):
    store.upsert_play_clip(2026, RAMS_GAME, "404", {
        "tweet_id": "2114474206234918976",
        "tweet_url": "https://x.com/NFL/status/2114474206234918976",
        "author": "NFL", "scorer": "Kyren Williams",
        "tweet_ts": 1761438000.0,
    })
    clips_map = store.get_play_clips(2026, [RAMS_GAME])
    plays_by_game = {RAMS_GAME: [
        {"play_id": "404", "is_td": True, "pid": "kyren"},
        {"play_id": "403", "is_td": True, "pid": "nacua"},
        {"play_id": "404", "is_td": False, "pid": "stafford"},
    ]}
    n = store.attach_clips_to_plays(plays_by_game, clips_map)
    rows = plays_by_game[RAMS_GAME]
    # Both rows of the matched play are stamped (the client lifts the
    # clip from any row of the play); the unmatched play is untouched.
    assert n == 2
    assert rows[0]["clip_tweet_id"] == "2114474206234918976"
    assert rows[2]["clip_tweet_id"] == "2114474206234918976"
    assert "clip_tweet_id" not in rows[1]  # unmatched play: unchanged

    moments = [
        {"kind": "td", "game_id": RAMS_GAME, "play_id": "404"},
        {"kind": "td", "game_id": RAMS_GAME, "play_id": "403"},
        {"kind": "big_gain", "game_id": RAMS_GAME, "play_id": "404"},
        {"kind": "turnover", "game_id": RAMS_GAME, "play_id": "404"},
        {"kind": "other", "game_id": RAMS_GAME, "play_id": "404"},
    ]
    assert store.attach_clips_to_moments(moments, clips_map) == 3
    assert moments[0]["clip_url"].endswith("2114474206234918976")
    assert moments[2]["clip_url"].endswith("2114474206234918976")
    assert moments[3]["clip_url"].endswith("2114474206234918976")
    assert "clip_url" not in moments[1]
    assert "clip_url" not in moments[4]


# ---------------------------------------------------------------------------
# Real shape: ESPN summary payload -> extracted rows -> wanted -> match
# ---------------------------------------------------------------------------

def test_real_espn_summary_shape_flows_to_a_match():
    from utils.scorezone import _iso_to_epoch, extract_espn_pbp_plays

    payload = {"drives": {"previous": [{
        "team": {"abbreviation": "LA"},
        "plays": [{
            "id": "401873021401",
            "sequenceNumber": "57",
            "text": "(Shotgun) M.Stafford pass short left to D.Allen "
                    "for 3 yards, TOUCHDOWN.",
            "clock": {"displayValue": "6:25"},
            "period": {"number": 1},
            "start": {"down": 2, "distance": 3,
                      "possessionText": "LV 3"},
            "end": {"possessionText": "LV 0"},
            "type": {"text": "Pass"},
            "scoringPlay": True,
            "wallclock": "2026-10-25T20:48:31Z",
            "homeScore": 0, "awayScore": 7,
        }],
    }]}}
    rows = extract_espn_pbp_plays(
        payload, RAMS_GAME,
        name_to_pid={"matthew stafford": "stafford",
                     "davis allen": "allen-d"},
    )
    td_rows = [r for r in rows if r.get("is_td")]
    assert td_rows, "extractor must flag the TD rows"
    assert all(r.get("wallclock") == "2026-10-25T20:48:31Z" for r in td_rows)

    wanted = clips.build_wanted_td_plays(
        RAMS_GAME, rows,
        {"stafford": "Matthew Stafford", "allen-d": "Davis Allen"},
        away="LAR", home="LV",
    )
    assert len(wanted) == 1
    assert "Davis Allen" in wanted[0]["scorers"]
    assert wanted[0]["wallclock"] == _iso_to_epoch("2026-10-25T20:48:31Z")

    matches = clips.match_tweets([BACKTEST_TWEETS[0]], wanted)
    assert [m["play_id"] for m in matches] == ["401873021401"]


# ---------------------------------------------------------------------------
# Pass orchestration with a fake fetcher (no network, no DB)
# ---------------------------------------------------------------------------

def test_clip_pass_matches_and_stores(monkeypatch):
    rows = _rams_rows()
    stored = []
    monkeypatch.setattr(store, "get_plays",
                        lambda season, gids: {RAMS_GAME: rows})
    monkeypatch.setattr(store, "get_play_clips", lambda season, gids: {})
    monkeypatch.setattr(
        store, "upsert_play_clip",
        lambda season, gid, pid, clip: stored.append((gid, pid, clip)) or True)

    class _FakeFetcher:
        def __init__(self):
            self.user_ids = {}

        def user_tweets(self, username, since_id=None, max_results=25):
            if username == "NFL":
                return [BACKTEST_TWEETS[3]]  # Kyren clip only
            return []

    from utils.scorezone import _iso_to_epoch

    now = _iso_to_epoch("2026-10-25T21:50:00Z")
    stats = clips.maybe_run_clip_pass(
        2026,
        [{"game_id": RAMS_GAME, "live": True, "final": False}],
        {pid: {"full_name": name, "position": "WR"}
         for pid, name in PID_TO_NAME.items()},
        now=float(now), fetcher=_FakeFetcher(),
    )
    assert stats["matched"] == 1
    assert stored and stored[0][1] == "404"
    assert stored[0][2]["tweet_id"] == "2114474206234918976"


def test_clip_pass_gated_without_token(monkeypatch):
    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    clips._last_pass_ts = 0.0
    stats = clips.maybe_run_clip_pass(
        2026, [{"game_id": RAMS_GAME, "live": True, "final": False}], {})
    assert stats == {}


# ---------------------------------------------------------------------------
# Backfill: windowed fetch, date discovery, orchestration, dry-run
# ---------------------------------------------------------------------------

def test_windowed_fetch_sends_time_range_and_follows_pagination():
    from utils.scorezone import _iso_to_epoch

    calls = []

    class _WindowHttp:
        def __call__(self, url, params, bearer):
            calls.append((url, dict(params)))
            if "/users/by/username/" in url:
                return {"data": {"id": "44196397"}}
            if "pagination_token" not in params:
                return {
                    "data": [{"id": "100", "text": "first",
                              "created_at": "2026-10-30T01:20:00Z"}],
                    "meta": {"next_token": "tok2"},
                }
            return {
                "data": [{"id": "101", "text": "second",
                          "created_at": "2026-10-30T01:34:18Z"}],
                "meta": {},
            }

    fetcher = clips.XClipFetcher("test-bearer", http_get=_WindowHttp())
    out = fetcher.user_tweets_window(
        "NFL",
        _iso_to_epoch("2026-10-30T01:16:48Z"),
        _iso_to_epoch("2026-10-30T01:46:48Z"),
    )
    assert [t["id"] for t in out] == ["100", "101"]
    assert all(t["author"] == "NFL" for t in out)
    tweet_calls = [p for u, p in calls if u.endswith("/tweets")]
    assert len(tweet_calls) == 2
    assert tweet_calls[0]["start_time"] == "2026-10-30T01:16:48Z"
    assert tweet_calls[0]["end_time"] == "2026-10-30T01:46:48Z"
    assert tweet_calls[0]["max_results"] == 100
    assert "pagination_token" not in tweet_calls[0]
    assert tweet_calls[1]["pagination_token"] == "tok2"
    assert tweet_calls[1]["start_time"] == "2026-10-30T01:16:48Z"


def test_games_final_on_date_filters_to_finals():
    payload = {"events": [
        {"date": "2026-10-30T00:15:00Z",
         "status": {"type": {"state": "post", "completed": True}},
         "competitions": [{"competitors": [
             {"homeAway": "away", "team": {"abbreviation": "CAR"},
              "score": "20"},
             {"homeAway": "home", "team": {"abbreviation": "GB"},
              "score": "27"},
         ]}]},
        {"date": "2026-10-29T17:00:00Z",
         "status": {"type": {"state": "pre", "completed": False}},
         "competitions": [{"competitors": [
             {"homeAway": "away", "team": {"abbreviation": "NYJ"},
              "score": ""},
             {"homeAway": "home", "team": {"abbreviation": "NE"},
              "score": ""},
         ]}]},
    ]}
    got = clips.games_final_on_date(
        "2026-10-29", http_get=lambda url, params: payload)
    # The extractor dates game ids from the UTC kickoff timestamp, so the
    # Thursday-night game (00:15Z Friday) carries 20261030. Ids stay
    # self-consistent: the payload joins on the same form everywhere.
    assert got == ["20261030_CAR@GB"]


def _tnf_summary_rows():
    """Play rows built from a real-shape ESPN summary payload (TNF)."""
    from utils.scorezone import extract_espn_pbp_plays

    payload = {"drives": {"previous": [{
        "team": {"abbreviation": "GB"},
        "plays": [{
            "id": "401873023384",
            "sequenceNumber": "84",
            "text": "(Shotgun) J.Love pass deep left to M.Golden "
                    "for 24 yards, TOUCHDOWN.",
            "clock": {"displayValue": "1:46"},
            "period": {"number": 2},
            "start": {"down": 1, "distance": 10,
                      "possessionText": "CAR 24"},
            "end": {"possessionText": "GB 0"},
            "type": {"text": "Pass"},
            "scoringPlay": True,
            "wallclock": "2026-10-30T01:31:48Z",
            "homeScore": 14, "awayScore": 7,
        }],
    }]}}
    return extract_espn_pbp_plays(
        payload, TNF_GAME,
        name_to_pid={"jordan love": "love", "matthew golden": "golden"},
    )


class _StatefulClipStore:
    def __init__(self):
        self.clips = {}
        self.upserts = []

    def get(self, season, gids):
        return dict(self.clips)

    def upsert(self, season, gid, play_id, clip):
        self.upserts.append((gid, play_id, clip))
        key = (gid, play_id)
        if key in self.clips:
            # Mirror prod: only an empty-media row can still change,
            # by gaining the media a later match carries.
            row = self.clips[key]
            if not row.get("video_url") and clip.get("video_url"):
                row["video_url"] = clip["video_url"]
                row["poster_url"] = clip.get("poster_url") or ""
                return True
            return False
        self.clips[key] = dict(clip)
        return True


class _WindowFetcher:
    def __init__(self, by_account):
        self.by_account = by_account
        self.calls = []
        self.user_ids = {}

    def user_tweets_window(self, username, start_ts, end_ts):
        self.calls.append((username, start_ts, end_ts))
        return list(self.by_account.get(username) or [])


def _backfill_setup(monkeypatch):
    store_fake = _StatefulClipStore()
    monkeypatch.setattr(store, "get_play_clips", store_fake.get)
    monkeypatch.setattr(store, "upsert_play_clip", store_fake.upsert)
    fetcher = _WindowFetcher({"NFL": [dict(
        BACKTEST_TWEETS[-1],
        video_url="https://video.twimg.com/amplify_video/golden.mp4",
        poster_url="https://pbs.twimg.com/amplify_video_thumb/golden.jpg",
    )]})
    players = {
        "love": {"full_name": "Jordan Love", "position": "QB"},
        "golden": {"full_name": "Matthew Golden", "position": "WR"},
    }
    return store_fake, fetcher, players


def test_backfill_matches_tnf_golden_td_from_summary(monkeypatch):
    from utils.scorezone import _iso_to_epoch

    store_fake, fetcher, players = _backfill_setup(monkeypatch)
    stats = clips.run_clip_backfill(
        2026, [TNF_GAME], fetcher=fetcher, nfl_players=players,
        rows_for_game=lambda gid: _tnf_summary_rows(),
    )
    game = stats["games"][0]
    assert game["error"] == ""
    assert game["wanted"] == 1
    assert game["matched"] == 1
    assert game["stored"] == 1
    assert stats["read_cost_usd"] == round(game["tweets"] * 0.005, 2)
    assert store_fake.upserts[0][2]["tweet_id"] == "2115980579091157136"
    # Fetch window pads the play wallclock by 15 min on both sides.
    wallclock = _iso_to_epoch("2026-10-30T01:31:48Z")
    nfl_call = next(c for c in fetcher.calls if c[0] == "NFL")
    assert nfl_call[1] == wallclock - 900
    assert nfl_call[2] == wallclock + 900


def test_backfill_dry_run_writes_nothing(monkeypatch):
    store_fake, fetcher, players = _backfill_setup(monkeypatch)
    stats = clips.run_clip_backfill(
        2026, [TNF_GAME], fetcher=fetcher, nfl_players=players,
        dry_run=True, rows_for_game=lambda gid: _tnf_summary_rows(),
    )
    assert stats["games"][0]["matched"] == 1
    assert stats["games"][0]["stored"] == 0
    assert store_fake.upserts == []
    assert store_fake.clips == {}


def test_backfill_second_run_is_idempotent(monkeypatch):
    store_fake, fetcher, players = _backfill_setup(monkeypatch)
    kwargs = dict(fetcher=fetcher, nfl_players=players,
                  rows_for_game=lambda gid: _tnf_summary_rows())
    first = clips.run_clip_backfill(2026, [TNF_GAME], **kwargs)
    assert first["games"][0]["stored"] == 1
    calls_after_first = len(fetcher.calls)
    second = clips.run_clip_backfill(2026, [TNF_GAME], **kwargs)
    game = second["games"][0]
    assert game["wanted"] == 0  # already clipped: skipped before fetching
    assert game["tweets"] == 0
    assert game["stored"] == 0
    assert len(fetcher.calls) == calls_after_first
    assert len(store_fake.upserts) == 1


def test_backfill_drop_tweet_evicts_wrong_clip_and_rematches(monkeypatch):
    # A wrongly matched clip (landscape video, so it reads as complete)
    # blocks its play forever unless evicted: --drop-tweet deletes the
    # row first, the play goes back to wanted, and the same run stores
    # the real clip.
    store_fake, fetcher, players = _backfill_setup(monkeypatch)
    play_id = "401873023384"
    store_fake.clips[(TNF_GAME, play_id)] = {
        "tweet_id": "999bad", "author": "NFL", "scorer": "Matthew Golden",
        "video_url": "https://video.twimg.com/amplify_video/9/vid/avc1/1280x720/bad.mp4",
        "poster_url": "",
    }

    def _delete(season, ids):
        doomed = [k for k, row in store_fake.clips.items()
                  if row.get("tweet_id") in set(ids)]
        for k in doomed:
            del store_fake.clips[k]
        return len(doomed)

    monkeypatch.setattr(store, "delete_play_clips_by_tweet", _delete)
    stats = clips.run_clip_backfill(
        2026, [TNF_GAME], fetcher=fetcher, nfl_players=players,
        rows_for_game=lambda gid: _tnf_summary_rows(),
        drop_tweet_ids=["999bad"],
    )
    game = stats["games"][0]
    assert stats["dropped"] == 1
    assert game["wanted"] == 1
    assert game["matched"] == 1
    assert game["stored"] == 1
    assert store_fake.clips[(TNF_GAME, play_id)]["tweet_id"] == (
        "2115980579091157136")


def test_backfill_drop_tweet_is_ignored_on_dry_run(monkeypatch):
    store_fake, fetcher, players = _backfill_setup(monkeypatch)
    calls = []
    monkeypatch.setattr(
        store, "delete_play_clips_by_tweet",
        lambda season, ids: calls.append(ids) or 0)
    stats = clips.run_clip_backfill(
        2026, [TNF_GAME], fetcher=fetcher, nfl_players=players,
        dry_run=True, rows_for_game=lambda gid: _tnf_summary_rows(),
        drop_tweet_ids=["999bad"],
    )
    assert calls == []
    assert stats["dropped"] == 0


def test_backfill_upgrades_medialess_clip_then_goes_idle(monkeypatch):
    # A clip stored before media capture (tweet read without video) is
    # re-wanted once, gains its MP4/poster, and then skips like any
    # complete clip. This is how the Thursday clips already in prod pick
    # up the native player.
    store_fake, fetcher, players = _backfill_setup(monkeypatch)
    bare = _WindowFetcher({"NFL": [BACKTEST_TWEETS[-1]]})
    kwargs = dict(nfl_players=players,
                  rows_for_game=lambda gid: _tnf_summary_rows())
    first = clips.run_clip_backfill(2026, [TNF_GAME], fetcher=bare, **kwargs)
    assert first["games"][0]["stored"] == 1
    key = next(iter(store_fake.clips))
    assert not store_fake.clips[key].get("video_url")
    second = clips.run_clip_backfill(2026, [TNF_GAME], fetcher=fetcher, **kwargs)
    assert second["games"][0]["wanted"] == 1
    assert second["games"][0]["stored"] == 1  # the media fill counts
    assert store_fake.clips[key]["video_url"].endswith("golden.mp4")
    third = clips.run_clip_backfill(2026, [TNF_GAME], fetcher=fetcher, **kwargs)
    assert third["games"][0]["wanted"] == 0
    assert third["games"][0]["stored"] == 0


def test_backfill_script_requires_bearer_token(monkeypatch):
    import importlib.util
    from pathlib import Path

    monkeypatch.delenv("X_BEARER_TOKEN", raising=False)
    path = (Path(__file__).resolve().parent.parent
            / "scripts" / "backfill_scorezone_clips.py")
    spec = importlib.util.spec_from_file_location(
        "backfill_scorezone_clips", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--game", TNF_GAME]) == 2


def test_clip_stream_url_transform():
    raw = "https://video.twimg.com/amplify_video/123/vid/avc1/1280x720/x.mp4"
    out = clips.clip_stream_url(raw)
    assert out.startswith("/api/clip-stream?u=")
    import urllib.parse as _up
    assert _up.unquote(out.split("?u=", 1)[1]) == raw
    # Non-twimg and empty values pass through untouched.
    assert clips.clip_stream_url("https://example.com/v.mp4") == "https://example.com/v.mp4"
    assert clips.clip_stream_url("") == ""


def test_attach_stamps_proxied_stream_url(fake_clips_db):
    store.upsert_play_clip(2026, RAMS_GAME, "404", {
        "tweet_id": "2114474206234918976",
        "tweet_url": "https://x.com/NFL/status/2114474206234918976",
        "author": "NFL", "scorer": "Kyren Williams",
        "tweet_ts": 1761438000.0,
        "video_url": "https://video.twimg.com/amplify_video/9/vid/avc1/1280x720/a.mp4",
        "poster_url": "https://pbs.twimg.com/amplify_video_thumb/9/img/p.jpg",
    })
    clips_map = store.get_play_clips(2026, [RAMS_GAME])
    plays_by_game = {RAMS_GAME: [{"play_id": "404", "is_td": True, "pid": "kyren"}]}
    assert store.attach_clips_to_plays(plays_by_game, clips_map) == 1
    row = plays_by_game[RAMS_GAME][0]
    # The store keeps the raw twimg URL; the payload carries the
    # same-origin stream URL (twimg 403s foreign-Referer hotlinks).
    assert row["clip_video_url"].startswith("/api/clip-stream?u=https%3A%2F%2Fvideo.twimg.com")
    assert row["clip_poster_url"] == "https://pbs.twimg.com/amplify_video_thumb/9/img/p.jpg"


# ---------------------------------------------------------------------------
# Graphic posts are not clips: team accounts post square "TOUCHDOWN"
# graphics seconds after a score; the broadcast highlight is landscape.
# ---------------------------------------------------------------------------

def _media_entry(variant_dims, mtype="video"):
    return {
        "type": mtype,
        "preview_image_url": "https://pbs.twimg.com/thumb/p.jpg",
        "variants": [
            {"content_type": "video/mp4", "bit_rate": br,
             "url": f"https://video.twimg.com/amplify_video/9/vid/avc1/{d}/x{br}.mp4"}
            for br, d in variant_dims
        ],
    }


def test_best_video_rejects_square_graphic():
    media = {"k1": _media_entry([(432000, "320x320"), (1280000, "720x720")])}
    tweet = {"attachments": {"media_keys": ["k1"]}}
    out = clips._best_video(tweet, media)
    assert out.get("graphic_media") is True
    assert "video_url" not in out


def test_best_video_accepts_landscape_broadcast():
    media = {"k1": _media_entry([(832000, "640x360"), (2176000, "1280x720")])}
    tweet = {"attachments": {"media_keys": ["k1"]}}
    out = clips._best_video(tweet, media)
    assert out["video_url"].endswith("1280x720/x2176000.mp4")
    assert not out.get("graphic_media")


def test_video_url_qualifies():
    assert clips.video_url_qualifies(
        "https://video.twimg.com/amplify_video/1/vid/avc1/1280x720/a.mp4")
    assert not clips.video_url_qualifies(
        "https://video.twimg.com/amplify_video/1/vid/avc1/720x720/a.mp4")
    assert not clips.video_url_qualifies(
        "https://video.twimg.com/amplify_video/1/vid/avc1/720x1280/a.mp4")
    assert clips.video_url_qualifies("https://video.twimg.com/plain.mp4")
    assert not clips.video_url_qualifies("")


def test_graphic_tweet_never_matches():
    graphic = dict(BACKTEST_TWEETS[0], graphic_media=True)
    matches = clips.match_tweets([graphic], _wanted())
    assert matches == []
    real = dict(BACKTEST_TWEETS[0],
                video_url="https://video.twimg.com/amplify_video/9/vid/avc1/1280x720/a.mp4")
    matches = clips.match_tweets([graphic, real], _wanted())
    assert len(matches) == 1
    assert matches[0]["video_url"].endswith("1280x720/a.mp4")


def test_upsert_replaces_graphic_row_with_broadcast(fake_clips_db):
    graphic = {
        "tweet_id": "900", "tweet_url": "https://x.com/Chiefs/status/900",
        "author": "Chiefs", "scorer": "Rashee Rice", "tweet_ts": 1761438000.0,
        "video_url": "https://video.twimg.com/amplify_video/9/vid/avc1/720x720/g.mp4",
        "poster_url": "https://pbs.twimg.com/thumb/g.jpg",
    }
    assert store.upsert_play_clip(2026, RAMS_GAME, "404", graphic) is True
    broadcast = {
        "tweet_id": "901", "tweet_url": "https://x.com/NFL/status/901",
        "author": "NFL", "scorer": "Rashee Rice", "tweet_ts": 1761438120.0,
        "video_url": "https://video.twimg.com/amplify_video/9/vid/avc1/1280x720/b.mp4",
        "poster_url": "https://pbs.twimg.com/thumb/b.jpg",
    }
    assert store.upsert_play_clip(2026, RAMS_GAME, "404", broadcast) is True
    got = store.get_play_clips(2026, [RAMS_GAME])[(RAMS_GAME, "404")]
    assert got["tweet_id"] == "901"
    assert got["video_url"].endswith("1280x720/b.mp4")
    # A qualifying row is never replaced by another qualifying match.
    other = dict(broadcast, tweet_id="902",
                 video_url="https://video.twimg.com/amplify_video/9/vid/avc1/1280x720/c.mp4")
    assert store.upsert_play_clip(2026, RAMS_GAME, "404", other) is False


def test_clip_pass_fills_media_for_pending_clip_via_lookup(monkeypatch):
    # A clip matched while its video was still transcoding is stored
    # media-less; the timeline never returns that tweet again (since_id),
    # so the pass must re-ask for it by id and fill the media in.
    rows = _rams_rows()
    existing = {
        (RAMS_GAME, "404"): {
            "game_id": RAMS_GAME, "play_id": "404", "tweet_id": "111",
            "tweet_url": "https://x.com/NFL/status/111", "author": "NFL",
            "scorer": "Kyren Williams", "ts": 1761438000.0,
            "video_url": "", "poster_url": "",
        }
    }
    upserts = []
    monkeypatch.setattr(store, "get_plays",
                        lambda season, gids: {RAMS_GAME: rows})
    monkeypatch.setattr(store, "get_play_clips",
                        lambda season, gids: existing)
    monkeypatch.setattr(
        store, "upsert_play_clip",
        lambda season, gid, pid, clip: upserts.append((gid, pid, clip)) or True)

    class _FakeFetcher:
        def __init__(self):
            self.user_ids = {}
            self.looked_up = []

        def user_tweets(self, username, since_id=None, max_results=25):
            return []

        def lookup_media(self, tweet_ids):
            self.looked_up = list(tweet_ids)
            return {"111": {
                "video_url": "https://video.twimg.com/amplify_video/9/vid/avc1/1280x720/a.mp4",
                "poster_url": "https://pbs.twimg.com/thumb/a.jpg",
            }}

    fetcher = _FakeFetcher()
    from utils.scorezone import _iso_to_epoch

    now = _iso_to_epoch("2026-10-25T21:50:00Z")
    stats = clips.maybe_run_clip_pass(
        2026,
        [{"game_id": RAMS_GAME, "live": True, "final": False}],
        {pid: {"full_name": name, "position": "WR"}
         for pid, name in PID_TO_NAME.items()},
        now=float(now), fetcher=fetcher,
    )
    assert fetcher.looked_up == ["111"]
    assert stats["filled"] == 1
    assert len(upserts) == 1
    gid, pid, clip = upserts[0]
    assert (gid, pid) == (RAMS_GAME, "404")
    assert clip["tweet_id"] == "111"
    assert clip["video_url"].endswith("1280x720/a.mp4")


def test_clip_pass_fills_pending_clip_after_match_window_closes(monkeypatch):
    # X has been observed finishing a clip's video 30+ minutes after the
    # post, long after the 17-minute match window closes. A stored
    # media-less clip must stay fill-eligible (48h) instead of being
    # stranded until someone runs a backfill.
    rows = _rams_rows()
    existing = {
        (RAMS_GAME, "404"): {
            "game_id": RAMS_GAME, "play_id": "404", "tweet_id": "111",
            "tweet_url": "https://x.com/NFL/status/111", "author": "NFL",
            "scorer": "Kyren Williams", "ts": 1761438000.0,
            "video_url": "", "poster_url": "",
        }
    }
    upserts = []
    monkeypatch.setattr(store, "get_plays",
                        lambda season, gids: {RAMS_GAME: rows})
    monkeypatch.setattr(store, "get_play_clips",
                        lambda season, gids: existing)
    monkeypatch.setattr(
        store, "upsert_play_clip",
        lambda season, gid, pid, clip: upserts.append((gid, pid, clip)) or True)

    class _FakeFetcher:
        def __init__(self):
            self.user_ids = {}
            self.looked_up = []

        def user_tweets(self, username, since_id=None, max_results=25):
            return []

        def lookup_media(self, tweet_ids):
            self.looked_up = list(tweet_ids)
            return {"111": {
                "video_url": "https://video.twimg.com/amplify_video/9/vid/avc1/1280x720/a.mp4",
                "poster_url": "https://pbs.twimg.com/thumb/a.jpg",
            }}

    fetcher = _FakeFetcher()
    pid_to_name = {pid: {"full_name": name, "position": "WR"}
                   for pid, name in PID_TO_NAME.items()}
    wanted_plays = clips.build_wanted_td_plays(
        RAMS_GAME, rows, pid_to_name, away="LAR", home="LV")
    wallclock = {w["play_id"]: w["wallclock"] for w in wanted_plays}["404"]
    stats = clips.maybe_run_clip_pass(
        2026,
        [{"game_id": RAMS_GAME, "live": False, "final": True}],
        pid_to_name,
        now=float(wallclock + 2 * 3600), fetcher=fetcher,
    )
    assert stats["wanted"] == 0  # match window long closed
    assert fetcher.looked_up == ["111"]
    assert stats["filled"] == 1
    assert len(upserts) == 1


# ---------------------------------------------------------------------------
# Interceptions: the defender is a featured name too (2026-11-19)
# ---------------------------------------------------------------------------

def test_interception_matches_defender_caption():
    # Tonight's shape (Colts@Texans): the pick caption leads with the
    # defender who took it, not the QB who threw it. The def_int row is
    # an individual defender, so his surname is scorer tier alongside
    # the QB's.
    names = {**_NAMES_EXT, "haulcy": "A.J. Haulcy"}
    rows = [
        _nrow("p1", "burrow", {"pass_att": 1, "int": 1},
              "2026-11-08T15:30:00Z", "Burrow pass intercepted by Haulcy"),
        _nrow("p1", "haulcy", {"def_int": 1},
              "2026-11-08T15:30:00Z", "Burrow pass intercepted by Haulcy"),
    ]
    wanted = clips.build_wanted_plays(
        "20261108_CIN@ATL", rows, names, away="CIN", home="ATL")
    assert len(wanted) == 1
    w = wanted[0]
    assert w["kind"] == "turnover"
    assert set(w["scorers"]) == {"Joe Burrow", "A.J. Haulcy"}
    matches = clips.match_tweets(
        [_tweet("int1", "A.J. Haulcy picks off Joe Burrow!",
                "2026-11-08T15:31:00Z")],
        wanted,
    )
    assert [m["play_id"] for m in matches] == ["p1"]
    # The stored scorer label is one of the play's featured names.
    assert matches[0]["scorer"] in {"Joe Burrow", "A.J. Haulcy"}
    # The INT shorthand is a play signal too.
    assert clips.has_play_signal("Haulcy with the INT!")


# ---------------------------------------------------------------------------
# Live pass second look: the since_id cursor can scroll past a clip
# ---------------------------------------------------------------------------

def test_clip_pass_rescan_recovers_cursor_missed_tweet(monkeypatch):
    # The incremental read advanced past Kyren's clip tweet in an
    # earlier pass (before the play was stored), so user_tweets returns
    # nothing -- but the play is 6 minutes old and unmatched, so the
    # pass takes its one time-window second look and recovers it.
    rows = _rams_rows()
    upserts = []
    monkeypatch.setattr(store, "get_plays",
                        lambda season, gids: {RAMS_GAME: rows})
    monkeypatch.setattr(store, "get_play_clips",
                        lambda season, gids: {})
    monkeypatch.setattr(
        store, "upsert_play_clip",
        lambda season, gid, pid, clip: upserts.append((gid, pid, clip)) or True)

    class _FakeFetcher:
        def __init__(self):
            self.user_ids = {}
            self.window_calls = []

        def user_tweets(self, username, since_id=None, max_results=25):
            return []

        def user_tweets_window(self, username, start_ts, end_ts):
            self.window_calls.append((username, start_ts, end_ts))
            return [_tweet("2114474206234918976",
                           "Kyren Williams extends the lead for the Rams.",
                           "2026-10-25T21:48:30Z")]

    fetcher = _FakeFetcher()
    from utils.scorezone import _iso_to_epoch

    now = _iso_to_epoch("2026-10-25T21:51:49Z")  # 6 min after the TD
    stats = clips.maybe_run_clip_pass(
        2026,
        [{"game_id": RAMS_GAME, "live": True, "final": False}],
        {pid: {"full_name": name, "position": "WR"}
         for pid, name in PID_TO_NAME.items()},
        now=float(now), fetcher=fetcher,
    )
    assert fetcher.window_calls  # the second look actually fired
    assert stats["matched"] == 1
    assert [(g, p) for g, p, _c in upserts] == [(RAMS_GAME, "404")]


# ---------------------------------------------------------------------------
# TNF 2026-11-19 (Colts@Texans): the two missed TDs, real captions
# ---------------------------------------------------------------------------

def test_tnf_hype_captions_match_their_tds():
    # Verified live 2026-11-19: all three @NFL TD clips posted ~2-3
    # minutes after the plays, landscape video, official account -- but
    # only Klein's caption carried TD vocabulary ("finds ... for six").
    # Collins' and Boutte's were pure hype and the play-signal gate
    # killed both, leaving 1 moment from a 3-TD game.
    names = {"stroud": "C.J. Stroud", "collins": "Nico Collins",
             "boutte": "Kayshon Boutte", "klein": "Marlin Klein"}

    def trow(play_id, pid, stat, wallclock):
        r = _row(play_id, pid, stat, wallclock)
        return r

    rows = [
        trow("c1", "stroud", {"pass_td": 1}, "2026-11-20T01:49:58Z"),
        trow("c1", "collins", {"rec_td": 1}, "2026-11-20T01:49:58Z"),
        trow("b1", "stroud", {"pass_td": 1}, "2026-11-20T02:09:14Z"),
        trow("b1", "boutte", {"rec_td": 1}, "2026-11-20T02:09:14Z"),
        trow("k1", "stroud", {"pass_td": 1}, "2026-11-20T03:22:56Z"),
        trow("k1", "klein", {"rec_td": 1}, "2026-11-20T03:22:56Z"),
    ]
    wanted = clips.build_wanted_td_plays(
        "20261119_IND@HOU", rows, names, away="IND", home="HOU")
    tweets = [
        _tweet("2123595089394229303",
               "STROUD. NICO. SIX.  INDvsHOU on Prime Stream on @NFLPlus",
               "2026-11-20T01:51:38Z"),
        _tweet("2123599940811387062",
               "BOUTTE JUMP BALL. ANOTHER ONE FOR STROUD.  "
               "INDvsHOU on Prime Stream on @NFLPlus",
               "2026-11-20T02:10:55Z"),
        _tweet("2123618818589429900",
               "Stroud finds German TE Marlin Klein for six! "
               "@nfldeutschland  INDvsHOU on Prime Stream on @NFLPlus",
               "2026-11-20T03:25:55Z"),
    ]
    matches = clips.match_tweets(tweets, wanted)
    got = {m["play_id"]: m["tweet_id"] for m in matches}
    assert got == {
        "c1": "2123595089394229303",
        "b1": "2123599940811387062",
        "k1": "2123618818589429900",
    }
    # Collins' caption names only the passer + first name: the clip
    # still lands on Collins' play with Collins as the stored scorer.
    collins = next(m for m in matches if m["play_id"] == "c1")
    assert collins["scorer"] == "Nico Collins"


# ---------------------------------------------------------------------------
# Non-video tweets are not clips (Kaedon, 2026-11-30: the finder kept
# surfacing PICTURES as clips) + the missed Egbuka TD (CAR@TB, MNF
# 2026-11-30). All captions / ids / timestamps / media shapes below are
# the REAL ones, read back from the X API and ESPN's summary on
# 2026-12-01: ESPN play 4018730942114, Mayfield to Egbuka for 8 yards,
# Q2 0:20, wallclock 2026-12-01T02:39:45Z.
# ---------------------------------------------------------------------------

EGBUKA_GAME = "20261130_CAR@TB"


def _egbuka_wanted():
    rows = [
        _row("4018730942114", "mayfield", {"pass_td": 1, "pass_yds": 8},
             "2026-12-01T02:39:45Z", "2", "0:20"),
        _row("4018730942114", "egbuka", {"rec_td": 1, "rec_yds": 8},
             "2026-12-01T02:39:45Z", "2", "0:20"),
    ]
    names = {"mayfield": "Baker Mayfield", "egbuka": "Emeka Egbuka"}
    return clips.build_wanted_plays(
        EGBUKA_GAME, rows, names, away="CAR", home="TB")


# The real @NFL clip: landscape video, posted 51s after the play, but
# the caption carries no TD vocabulary at all -- "Baker to Egbuka" is
# the whole play description.
NFL_EGBUKA_CAPTION = (
    "Baker to Egbuka at the end of the first half!\n\n"
    "CARvsTB on ESPN\u2028Stream on @NFLPlus https://t.co/NCz37XTLsf")

# The real @Buccaneers post, 2s earlier: first name only, and the video
# is a portrait 1080x1350 crop (all MP4 variants portrait).
BUCS_EGBUKA_CAPTION = "Emeka finishes the drive for 6\ufe0f\u20e3! https://t.co/WgmAiE3IT2"
BUCS_EGBUKA_MEDIA = {"13_1": {
    "media_key": "13_1", "type": "video",
    "preview_image_url": "https://pbs.twimg.com/media/HSrBV7mWYAEzjnw.jpg",
    "variants": [
        {"bit_rate": 950000, "content_type": "video/mp4",
         "url": "https://video.twimg.com/amplify_video/2101691549801197568/vid/avc1/480x600/a.mp4"},
        {"bit_rate": 632000, "content_type": "video/mp4",
         "url": "https://video.twimg.com/amplify_video/2101691549801197568/vid/avc1/320x400/b.mp4"},
        {"bit_rate": 10368000, "content_type": "video/mp4",
         "url": "https://video.twimg.com/amplify_video/2101691549801197568/vid/avc1/1080x1350/c.mp4"},
        {"content_type": "application/x-mpegURL",
         "url": "https://video.twimg.com/amplify_video/2101691549801197568/pl/x.m3u8"},
        {"bit_rate": 2176000, "content_type": "video/mp4",
         "url": "https://video.twimg.com/amplify_video/2101691549801197568/vid/avc1/720x900/d.mp4"},
    ]}}
NFL_EGBUKA_MEDIA = {"16_1": {
    "media_key": "16_1", "type": "video",
    "preview_image_url": "https://pbs.twimg.com/amplify_video_thumb/2127593605409701888/img/p.jpg",
    "variants": [
        {"bit_rate": 10368000, "content_type": "video/mp4",
         "url": "https://video.twimg.com/amplify_video/2127593605409701888/vid/avc1/1920x1080/a.mp4"},
        {"bit_rate": 2176000, "content_type": "video/mp4",
         "url": "https://video.twimg.com/amplify_video/2127593605409701888/vid/avc1/1280x720/b.mp4"},
    ]}}


def test_name_to_name_caption_is_a_play_signal():
    assert clips.has_play_signal(NFL_EGBUKA_CAPTION)
    assert clips.has_play_signal("Burrow to Chase for the win")
    assert clips.has_play_signal("STROUD TO NICO FOR THE WIN")
    # Prose "to" is not a completion: both names must be capitalised.
    assert not clips.has_play_signal(
        "The road to the playoffs runs through Tampa")
    assert not clips.has_play_signal("Happy birthday to Egbuka")


def test_egbuka_td_matches_the_real_nfl_clip():
    bucs = clips._tweet_dict(
        {"id": "2127593668575953263", "text": BUCS_EGBUKA_CAPTION,
         "created_at": "2026-12-01T02:40:34.000Z",
         "attachments": {"media_keys": ["13_1"]}},
        "Buccaneers", BUCS_EGBUKA_MEDIA)
    # The Bucs post is a portrait crop: the graphic rule skips it, as
    # designed -- it is not the landscape broadcast clip.
    assert bucs.get("graphic_media") is True
    nfl = clips._tweet_dict(
        {"id": "2127593677174239411", "text": NFL_EGBUKA_CAPTION,
         "created_at": "2026-12-01T02:40:36.000Z",
         "attachments": {"media_keys": ["16_1"]}},
        "NFL", NFL_EGBUKA_MEDIA)
    assert nfl["video_url"].endswith("1280x720/b.mp4")
    matches = clips.match_tweets([bucs, nfl], _egbuka_wanted())
    assert len(matches) == 1
    assert matches[0]["play_id"] == "4018730942114"
    assert matches[0]["tweet_id"] == "2127593677174239411"
    assert matches[0]["scorer"] == "Emeka Egbuka"
    assert matches[0]["video_url"].endswith("1280x720/b.mp4")


def test_first_name_only_caption_matches_as_last_tier():
    # The real Bucs caption shape (scorer's first name, a play signal,
    # nothing else) with a landscape video: the first-name tier claims
    # it when no surname caption fits.
    tweet = dict(
        _tweet("2127593668575953263", BUCS_EGBUKA_CAPTION,
               "2026-12-01T02:40:34.000Z", author="Buccaneers"),
        video_url="https://video.twimg.com/x/1280x720/v.mp4")
    matches = clips.match_tweets([tweet], _egbuka_wanted())
    assert [m["play_id"] for m in matches] == ["4018730942114"]
    assert matches[0]["scorer"] == "Emeka Egbuka"


def test_first_name_tier_stays_ambiguous_and_loses_to_surnames():
    rows = [
        _row("e1", "mayfield", {"pass_td": 1}, "2026-12-01T02:39:45Z"),
        _row("e1", "egbuka", {"rec_td": 1}, "2026-12-01T02:39:45Z"),
        _row("e2", "mayfield", {"pass_td": 1}, "2026-12-01T02:44:45Z"),
        _row("e2", "egbuka-e", {"rec_td": 1}, "2026-12-01T02:44:45Z"),
    ]
    names = {"mayfield": "Baker Mayfield", "egbuka": "Emeka Egbuka",
             "egbuka-e": "Emeka Eze"}
    wanted = clips.build_wanted_plays(
        EGBUKA_GAME, rows, names, away="CAR", home="TB")
    # Two Emekas inside one window: a first-name caption fits both.
    vague = _tweet("f1", "Emeka finishes the drive for 6!",
                   "2026-12-01T02:45:30.000Z", author="Buccaneers")
    assert clips.match_tweets([vague], wanted) == []
    # A surname caption still lands precisely on its own play.
    specific = _tweet("f2", "Baker to Egbuka at the end of the first half!",
                      "2026-12-01T02:40:36.000Z")
    matches = clips.match_tweets([specific], wanted)
    assert [m["play_id"] for m in matches] == ["e1"]


def test_first_name_of_requires_four_chars():
    assert clips.first_name_of("Emeka Egbuka") == "emeka"
    assert clips.first_name_of("Tee Higgins") == ""
    assert clips.first_name_of("Ja'Marr Chase") == ""
    assert clips.first_name_of("") == ""


def test_best_video_flags_photo_only_media():
    media = {"k1": {"media_key": "k1", "type": "photo",
                    "preview_image_url": "https://pbs.twimg.com/media/x.jpg"}}
    out = clips._best_video({"attachments": {"media_keys": ["k1"]}}, media)
    assert out.get("non_video_media") is True
    assert "video_url" not in out


def test_best_video_flags_gif_only_and_medialess_tweets():
    media = {"k1": {"media_key": "k1", "type": "animated_gif",
                    "variants": [{"content_type": "video/mp4",
                                  "url": "https://video.twimg.com/x/720x720/g.mp4"}]}}
    out = clips._best_video({"attachments": {"media_keys": ["k1"]}}, media)
    assert out.get("non_video_media") is True
    assert clips._best_video({}, {}).get("non_video_media") is True
    assert clips._best_video(
        {"attachments": {"media_keys": []}}, {}).get(
            "non_video_media") is True


def test_best_video_transcoding_video_is_not_flagged():
    # Video media present, MP4 variants not published yet: unknown,
    # not non-video -- the matcher may store it and the fill pass
    # completes it later.
    media = {"k1": {"media_key": "k1", "type": "video",
                    "preview_image_url": "https://pbs.twimg.com/thumb/p.jpg",
                    "variants": []}}
    out = clips._best_video({"attachments": {"media_keys": ["k1"]}}, media)
    assert out == {}


def test_photo_tweet_never_matches_and_real_clip_still_wins():
    photo = dict(
        _tweet("p1", "Baker to Egbuka at the end of the first half!",
               "2026-12-01T02:40:36.000Z"),
        non_video_media=True)
    assert clips.match_tweets([photo], _egbuka_wanted()) == []
    real = dict(
        _tweet("2127593677174239411", NFL_EGBUKA_CAPTION,
               "2026-12-01T02:40:36.000Z"),
        video_url="https://video.twimg.com/amplify_video/2127593605409701888/vid/avc1/1280x720/b.mp4")
    matches = clips.match_tweets([photo, real], _egbuka_wanted())
    assert len(matches) == 1
    assert matches[0]["tweet_id"] == "2127593677174239411"


def test_fetcher_shapes_photo_tweet_as_non_video():
    payload = {
        "data": [{
            "id": "2127594768393801854", "text": "At the half https://t.co/x",
            "created_at": "2026-12-01T02:44:56.000Z",
            "attachments": {"media_keys": ["3_1"]},
        }],
        "includes": {"media": [{
            "media_key": "3_1", "type": "photo",
            "preview_image_url": "https://pbs.twimg.com/media/half.jpg",
        }]},
    }

    def _http(url, params, bearer):
        if "/users/by/username/" in url:
            return {"data": {"id": "1"}}
        return payload

    fetcher = clips.XClipFetcher("test-bearer", http_get=_http)
    out = fetcher.user_tweets("Buccaneers")
    assert out[0].get("non_video_media") is True
    assert "video_url" not in out[0]


def test_purge_nonvideo_clips_evicts_only_confirmed_pictures(
        fake_clips_db):
    # A picture "clip" stored before the gate (empty video_url) and a
    # still-transcoding real clip (also empty video_url): the purge
    # re-reads both tweets and evicts only the picture.
    base = {"tweet_url": "https://x.com/NFL/status/111", "author": "NFL",
            "scorer": "Emeka Egbuka", "tweet_ts": 1796092836.0}
    assert store.upsert_play_clip(
        2026, EGBUKA_GAME, "4018730942114", dict(base, tweet_id="111"))
    assert store.upsert_play_clip(
        2026, EGBUKA_GAME, "4018730942999", dict(base, tweet_id="222"))

    class _PurgeFetcher:
        def lookup_media(self, tweet_ids):
            return {
                "111": {"non_video_media": True},
                "222": {"video_url": "https://video.twimg.com/x/1280x720/v.mp4",
                        "poster_url": ""},
            }

    stats = clips.purge_nonvideo_clips(
        2026, [EGBUKA_GAME], fetcher=_PurgeFetcher())
    assert stats["checked"] == 2
    assert stats["purged"] == 1
    got = store.get_play_clips(2026, [EGBUKA_GAME])
    assert (EGBUKA_GAME, "4018730942114") not in got
    assert got[(EGBUKA_GAME, "4018730942999")]["tweet_id"] == "222"
    # Dry run flags without deleting.
    assert store.upsert_play_clip(
        2026, EGBUKA_GAME, "4018730942114", dict(base, tweet_id="111"))
    stats = clips.purge_nonvideo_clips(
        2026, [EGBUKA_GAME], fetcher=_PurgeFetcher(), dry_run=True)
    assert stats["purged"] == 0
    assert stats["flagged"] == 1
    assert (EGBUKA_GAME, "4018730942114") in store.get_play_clips(
        2026, [EGBUKA_GAME])


def test_wanted_plays_turnover_classification_is_stat_only():
    """A fumble the offense keeps (own recovery / out of bounds) is not
    a turnover wanted play: the booth line says FUMBLES, but no row
    carries a turnover stat, so the play classifies as an ordinary play
    (still clip-matchable, at the lower tier). A real pick on stat
    evidence still classifies as a turnover."""
    rows = [
        _nrow("f1", "bijan", {"rush_yds": 6}, "2026-11-08T15:10:00Z",
              "Run for 6 yards, FUMBLES, recovered by ATL at ATL 40"),
        _nrow("i1", "burrow", {"int": 1, "pass_att": 1},
              "2026-11-08T15:20:00Z",
              "Pass intended for Chase INTERCEPTED by BAL"),
        _nrow("i1", "chase", {"targets": 1}, "2026-11-08T15:20:00Z",
              "Pass intended for Chase INTERCEPTED by BAL"),
    ]
    wanted = clips.build_wanted_plays(
        "20261108_ATL@BAL", rows, _NAMES_EXT, away="ATL", home="BAL")
    kinds = {w["play_id"]: w["kind"] for w in wanted}
    assert kinds["f1"] == "play"
    assert kinds["i1"] == "turnover"
