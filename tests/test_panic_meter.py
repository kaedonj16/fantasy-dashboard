"""Panic Meter engine: doctrine gates, caps, evidence, freeze, grading.

The engine is pure over a normalized weekly series, so every case is
synthetic: small rooms built week by week, with the gate or cap under
test isolated. Doctrine references are the method guide
(panic-meter-when-to-worry) and Kaedon's hard rules of 2026-12-14 /
2026-12-21 (injured and returned fill-ins never board; a completed,
universally known collapse is not panic; volume and matchup are
audited before the one-week cap).
"""
import pytest

pytest.importorskip("flask")

from dashboard_services import panic_meter as pm


def row(week, team, targets=0, carries=0, pass_att=0, ppg=0.0, snap=70.0,
        rec_yd=0.0, rush_yd=0.0, pass_yd=0.0):
    return {
        "week": week, "team": team, "targets": targets, "carries": carries,
        "pass_att": pass_att, "ppr_pts": ppg, "snap_pct": snap,
        "touches": carries, "rec_yards": rec_yd, "rush_yards": rush_yd,
        "pass_yards": pass_yd,
    }


def add(series, meta, pid, name, pos, team, rows):
    series[pid] = rows
    meta[pid] = {"name": name, "pos": pos, "team": team}


def filler_qb(series, meta, team, att=30, ppg=18.0, weeks=range(1, 10)):
    pid = f"qb-{team}"
    add(series, meta, pid, f"QB {team}", "QB", team,
        [row(w, team, pass_att=att, ppg=ppg, pass_yd=240.0) for w in weeks])
    return pid


def flip_victim(series, meta):
    """A lead RB whose room flips in Week 7 and confirms: the
    Jeanty/Dobbins pattern from the hand-authored Week 9 board."""
    filler_qb(series, meta, "DEN")
    add(series, meta, "victim", "Flip Victim", "RB", "DEN",
        [row(w, "DEN", targets=4, carries=18, ppg=15.0, snap=72.0,
             rush_yd=80.0) for w in range(1, 7)]
        + [row(7, "DEN", targets=3, carries=5, ppg=5.0, snap=38.0, rush_yd=20.0),
           row(8, "DEN", targets=3, carries=4, ppg=4.0, snap=35.0, rush_yd=16.0),
           row(9, "DEN", targets=2, carries=4, ppg=3.2, snap=33.0, rush_yd=18.0)])
    add(series, meta, "usurper", "The Usurper", "RB", "DEN",
        [row(w, "DEN", targets=1, carries=6, ppg=6.0, snap=30.0) for w in range(1, 7)]
        + [row(7, "DEN", targets=4, carries=17, ppg=17.0, snap=65.0),
           row(8, "DEN", targets=4, carries=18, ppg=18.0, snap=66.0),
           row(9, "DEN", targets=4, carries=17, ppg=18.8, snap=64.0)])


def test_room_flip_reaches_panic_band_with_evidence():
    series, meta = {}, {}
    flip_victim(series, meta)
    board = pm.compute_panic_board(series, meta, 2026, 9)
    rows = {r["player_id"]: r for r in board["rows"]}
    assert "victim" in rows
    v = rows["victim"]
    assert v["score"] >= 7 and v["band"] in ("Panic", "Full Panic")
    assert v["fields"]["structural"].get("room_flip") == "The Usurper"
    assert len(v["evidence"]) >= 2
    assert any("flip has held" in line for line in v["evidence"])


def test_injured_player_never_boards():
    series, meta = {}, {}
    flip_victim(series, meta)
    board = pm.compute_panic_board(series, meta, 2026, 9,
                                   availability={"victim": "Out"})
    assert all(r["player_id"] != "victim" for r in board["rows"])
    ex = {e["player_id"]: e for e in board["excluded"]}
    assert ex["victim"]["reason"] == "injured"


def test_inactive_latest_game_never_boards():
    series, meta = {}, {}
    flip_victim(series, meta)
    series["victim"] = series["victim"][:-1]  # no Week 9 row, team played
    board = pm.compute_panic_board(series, meta, 2026, 9)
    assert all(r["player_id"] != "victim" for r in board["rows"])
    ex = {e["player_id"]: e for e in board["excluded"]}
    assert ex["victim"]["reason"] == "injured"


def test_fill_in_whose_starter_returned_never_boards():
    series, meta = {}, {}
    filler_qb(series, meta, "MIA")
    # The starter: 10 targets a game, out Weeks 6-8, back Week 9.
    add(series, meta, "starter", "The Starter", "WR", "MIA",
        [row(w, "MIA", targets=10, ppg=14.0, rec_yd=80.0) for w in range(1, 6)]
        + [row(9, "MIA", targets=10, ppg=14.0, rec_yd=82.0)])
    # The fill-in: 3 targets a game, spikes to 9 while the starter is
    # out, still busy in Week 9 but the starter is back.
    add(series, meta, "fillin", "The Fill-In", "WR", "MIA",
        [row(w, "MIA", targets=3, ppg=5.0, rec_yd=25.0) for w in range(1, 6)]
        + [row(6, "MIA", targets=9, ppg=12.0, rec_yd=70.0),
           row(7, "MIA", targets=9, ppg=12.5, rec_yd=72.0),
           row(8, "MIA", targets=9, ppg=11.0, rec_yd=66.0),
           row(9, "MIA", targets=7, ppg=9.0, rec_yd=50.0)])
    board = pm.compute_panic_board(series, meta, 2026, 9)
    assert all(r["player_id"] != "fillin" for r in board["rows"])
    ex = {e["player_id"]: e for e in board["excluded"]}
    assert ex["fillin"]["reason"] == "fill_in_returned"


def test_completed_collapse_is_not_panic():
    series, meta = {}, {}
    filler_qb(series, meta, "NO")
    # 50 filler RBs so recent-PPG ranks have room to bury him.
    for i in range(50):
        team = f"T{i}"
        filler_qb(series, meta, team)
        add(series, meta, f"f{i}", f"Filler {i}", "RB", team,
            [row(w, team, targets=2, carries=12, ppg=11.0, snap=55.0)
             for w in range(1, 6)]
            + [row(w, team, targets=2, carries=12, ppg=9.0, snap=55.0)
               for w in range(6, 10)])
    # The faded star: lead back Weeks 1-5, third back Weeks 6-9.
    add(series, meta, "star", "Faded Star", "RB", "NO",
        [row(w, "NO", targets=5, carries=17, ppg=17.0, snap=70.0)
         for w in range(1, 6)]
        + [row(w, "NO", targets=2, carries=5, ppg=5.0, snap=30.0)
           for w in range(6, 10)])
    for pid, nm in (("roomA", "Room A"), ("roomB", "Room B")):
        add(series, meta, pid, nm, "RB", "NO",
            [row(w, "NO", targets=2, carries=6, ppg=7.0, snap=35.0)
             for w in range(1, 6)]
            + [row(w, "NO", targets=3, carries=13, ppg=12.0, snap=55.0)
               for w in range(6, 10)])
    board = pm.compute_panic_board(series, meta, 2026, 9)
    assert all(r["player_id"] != "star" for r in board["rows"])
    ex = {e["player_id"]: e for e in board["excluded"]}
    assert ex["star"]["reason"] == "collapse_complete"


def test_secure_volume_one_dud_stays_low():
    """The Lamb rule: elite secure targets, one bad week. Volume is
    audited before the cap, so there is almost nothing to score."""
    series, meta = {}, {}
    filler_qb(series, meta, "DAL")
    add(series, meta, "elite", "Secure Elite", "WR", "DAL",
        [row(w, "DAL", targets=11, ppg=18.0, snap=90.0, rec_yd=95.0)
         for w in range(1, 7)]
        + [row(7, "DAL", targets=11, ppg=17.0, snap=90.0, rec_yd=90.0),
           row(8, "DAL", targets=11, ppg=16.0, snap=91.0, rec_yd=88.0),
           row(9, "DAL", targets=10, ppg=4.0, snap=89.0, rec_yd=30.0)])
    add(series, meta, "wr2", "Second WR", "WR", "DAL",
        [row(w, "DAL", targets=6, ppg=9.0, snap=70.0) for w in range(1, 10)])
    board = pm.compute_panic_board(series, meta, 2026, 9)
    rows = {r["player_id"]: r for r in board["rows"]}
    if "elite" in rows:
        assert rows["elite"]["score"] <= 2


def test_one_week_drop_caps_at_monitor():
    series, meta = {}, {}
    filler_qb(series, meta, "KC")
    add(series, meta, "back", "One Week Back", "RB", "KC",
        [row(w, "KC", targets=4, carries=16, ppg=14.0, snap=65.0,
             rush_yd=80.0) for w in range(1, 7)]
        + [row(7, "KC", targets=4, carries=16, ppg=8.0, snap=64.0,
               rush_yd=35.0),
           row(8, "KC", targets=4, carries=15, ppg=8.0, snap=65.0,
               rush_yd=32.0),
           row(9, "KC", targets=1, carries=5, ppg=3.0, snap=30.0,
               rush_yd=10.0)])
    add(series, meta, "back2", "Other Back", "RB", "KC",
        [row(w, "KC", targets=2, carries=8, ppg=8.0, snap=40.0)
         for w in range(1, 10)])
    board = pm.compute_panic_board(series, meta, 2026, 9)
    rows = {r["player_id"]: r for r in board["rows"]}
    assert rows["back"]["score"] <= pm.ONE_WEEK_CAP
    assert "one_week" in rows["back"]["fields"]["caps"]


def test_persistence_gate_caps_without_trend_or_structure():
    series, meta = {}, {}
    filler_qb(series, meta, "HOU", att=34, ppg=30.0)
    # Share dips, spikes back mid-window, dips again: a real decline
    # on average, but not three straight weeks of it, and no flip.
    shares = [(30, 15.0), (30, 15.0), (30, 15.0), (30, 15.0), (30, 15.0), (30, 15.0)]
    rec = []
    plan = [(16, 6.0), (28, 7.0), (16, 5.0)]  # targets, ppg for Weeks 7-9
    add(series, meta, "waver", "Wavering WR", "WR", "HOU",
        [row(w, "HOU", targets=t, ppg=p, snap=80.0, rec_yd=t * 5.0)
         for w, (t, p) in enumerate(shares, start=1)]
        + [row(7 + i, "HOU", targets=t, ppg=p, snap=80.0, rec_yd=t * 2.0)
           for i, (t, p) in enumerate(plan)])
    add(series, meta, "mate", "Teammate", "WR", "HOU",
        [row(w, "HOU", targets=20, ppg=22.0, snap=85.0) for w in range(1, 7)]
        + [row(w, "HOU", targets=20, ppg=8.0, snap=85.0) for w in range(7, 10)])
    board = pm.compute_panic_board(series, meta, 2026, 9)
    rows = {r["player_id"]: r for r in board["rows"]}
    assert rows["waver"]["score"] <= pm.PERSISTENCE_CAP
    assert "persistence" in rows["waver"]["fields"]["caps"]


def test_top5_protection_without_structure():
    series, meta = {}, {}
    filler_qb(series, meta, "CIN")
    # The pool's top baseline producer slides on production only,
    # role intact, no flip: capped out of the Panic band.
    add(series, meta, "topdog", "Top Dog", "WR", "CIN",
        [row(w, "CIN", targets=12, ppg=24.0, snap=92.0, rec_yd=110.0)
         for w in range(1, 7)]
        + [row(7, "CIN", targets=11, ppg=12.0, snap=91.0, rec_yd=55.0),
           row(8, "CIN", targets=11, ppg=11.0, snap=90.0, rec_yd=52.0),
           row(9, "CIN", targets=10, ppg=10.0, snap=92.0, rec_yd=48.0)])
    add(series, meta, "chaser", "Chaser", "WR", "CIN",
        [row(w, "CIN", targets=7, ppg=10.0, snap=75.0) for w in range(1, 10)])
    board = pm.compute_panic_board(series, meta, 2026, 9)
    rows = {r["player_id"]: r for r in board["rows"]}
    if "topdog" in rows:
        assert rows["topdog"]["score"] <= pm.TOP5_CAP


def test_level_reset_tail_at_new_level_unit():
    def srow(share, opp=20.0):
        return {"opp_share": share, "opp": opp}
    base = [srow(50.0)] * 4 + [srow(20.0)] * 3
    cut, reset = pm._reset_baseline(base)
    assert reset is True and cut == base[-3:]
    # Tail still near the old level: no reset.
    base2 = [srow(50.0)] * 4 + [srow(40.0)] * 3
    cut2, reset2 = pm._reset_baseline(base2)
    assert reset2 is False and cut2 == base2
    # Too few games to have an earlier segment: no reset.
    cut3, reset3 = pm._reset_baseline([srow(50.0)] * 3 + [srow(20.0)] * 2)
    assert reset3 is False


def _level_shift_victim(series, meta):
    """The Aaron Jones pattern: five weeks as the lead back, a level
    shift down in Weeks 6-8, three stable weeks at the new level,
    then a second, fresh drop in Weeks 12-14."""
    filler_qb(series, meta, "LV")
    add(series, meta, "mate", "The Mate", "RB", "LV",
        [row(w, "LV", targets=2, carries=8, ppg=8.0, snap=45.0)
         for w in range(1, 15)])
    add(series, meta, "jonesy", "Level Shift Back", "RB", "LV",
        [row(w, "LV", targets=5, carries=20, ppg=16.0, snap=75.0,
             rush_yd=85.0, rec_yd=30.0) for w in range(1, 6)]
        + [row(w, "LV", targets=2, carries=6, ppg=5.0, snap=35.0,
               rush_yd=22.0, rec_yd=8.0) for w in range(6, 9)]
        + [row(w, "LV", targets=2, carries=6, ppg=6.5, snap=38.0,
               rush_yd=26.0, rec_yd=10.0) for w in range(9, 12)]
        + [row(w, "LV", targets=1, carries=2, ppg=2.0, snap=20.0,
               rush_yd=6.0, rec_yd=4.0) for w in range(12, 15)])


def test_level_shift_boards_then_resets_then_reboards_on_fresh_drop():
    series, meta = {}, {}
    _level_shift_victim(series, meta)
    # Week 9: the shift just filled the window. He boards, hard.
    board9 = pm.compute_panic_board(series, meta, 2026, 9)
    rows9 = {r["player_id"]: r for r in board9["rows"]}
    assert rows9["jonesy"]["score"] >= 7
    # Week 11: three stable weeks at the new level, baseline reset.
    # The same old drop no longer boards him.
    board11 = pm.compute_panic_board(series, meta, 2026, 11)
    assert all(r["player_id"] != "jonesy" for r in board11["rows"])
    # Week 14: a fresh drop from the new level boards him again,
    # measured against the reset baseline.
    board14 = pm.compute_panic_board(series, meta, 2026, 14)
    rows14 = {r["player_id"]: r for r in board14["rows"]}
    assert "jonesy" in rows14
    assert rows14["jonesy"]["fields"]["level_reset"] is True
    assert rows14["jonesy"]["score"] >= 5


def test_monitor_promotion_both_down():
    series, meta = {}, {}
    add(series, meta, "qb", "QB MIA", "QB", "MIA",
        [row(w, "MIA", pass_att=30, ppg=18.0, pass_yd=240.0) for w in range(1, 7)]
        + [row(w, "MIA", pass_att=30, ppg=12.0, pass_yd=240.0) for w in range(7, 10)])
    add(series, meta, "victim", "Fading WR", "WR", "MIA",
        [row(w, "MIA", targets=10, ppg=14.0, snap=80.0, rec_yd=80.0)
         for w in range(1, 7)]
        + [row(7, "MIA", targets=8, ppg=10.0, snap=80.0, rec_yd=55.0),
           row(8, "MIA", targets=8, ppg=10.0, snap=80.0, rec_yd=55.0),
           row(9, "MIA", targets=7, ppg=9.0, snap=80.0, rec_yd=50.0)])
    add(series, meta, "wr2", "Second WR", "WR", "MIA",
        [row(w, "MIA", targets=10, ppg=10.0, snap=75.0, rec_yd=60.0)
         for w in range(1, 10)])
    add(series, meta, "wr3", "Third WR", "WR", "MIA",
        [row(w, "MIA", targets=5, ppg=6.0, snap=60.0, rec_yd=30.0)
         for w in range(1, 10)])
    board = pm.compute_panic_board(series, meta, 2026, 9)
    rows = {r["player_id"]: r for r in board["rows"]}
    v = rows["victim"]
    assert v["score"] == 5 and v["band"] == "Worry"
    assert "monitor_promotion" in v["fields"]["caps"]


def test_one_week_cap_blocks_promotion():
    series, meta = {}, {}
    filler_qb(series, meta, "KC")
    add(series, meta, "back", "One Week Back", "RB", "KC",
        [row(w, "KC", targets=4, carries=16, ppg=14.0, snap=65.0,
             rush_yd=80.0) for w in range(1, 7)]
        + [row(7, "KC", targets=4, carries=16, ppg=8.0, snap=64.0,
               rush_yd=35.0),
           row(8, "KC", targets=4, carries=15, ppg=8.0, snap=65.0,
               rush_yd=32.0),
           row(9, "KC", targets=1, carries=5, ppg=3.0, snap=30.0,
               rush_yd=10.0)])
    add(series, meta, "back2", "Other Back", "RB", "KC",
        [row(w, "KC", targets=2, carries=8, ppg=8.0, snap=40.0)
         for w in range(1, 10)])
    board = pm.compute_panic_board(series, meta, 2026, 9)
    rows = {r["player_id"]: r for r in board["rows"]}
    # His window ratios are Panic-shaped, but the drop is one game:
    # the one-week cap owns him and promotion must not fire.
    assert rows["back"]["score"] == 4
    assert "monitor_promotion" not in rows["back"]["fields"]["caps"]


def test_token_appearance_after_absence_is_injured():
    series, meta = {}, {}
    filler_qb(series, meta, "DEN")
    add(series, meta, "mate", "Mate Back", "RB", "DEN",
        [row(w, "DEN", targets=2, carries=8, ppg=8.0, snap=45.0)
         for w in range(1, 11)])
    add(series, meta, "tok", "Token Return", "RB", "DEN",
        [row(w, "DEN", targets=4, carries=16, ppg=14.0, snap=65.0,
             rush_yd=75.0, rec_yd=25.0) for w in range(1, 8)]
        + [row(8, "DEN", targets=4, carries=15, ppg=13.0, snap=62.0,
               rush_yd=70.0, rec_yd=24.0),
           row(10, "DEN", targets=0, carries=1, ppg=0.0, snap=2.0,
               rush_yd=2.0)])
    board = pm.compute_panic_board(series, meta, 2026, 10)
    assert all(r["player_id"] != "tok" for r in board["rows"])
    ex = {e["player_id"]: e for e in board["excluded"]}
    assert ex["tok"]["reason"] == "injured"
    assert "token" in ex["tok"]["detail"]


def test_real_return_game_is_not_a_token_appearance():
    series, meta = {}, {}
    filler_qb(series, meta, "DEN")
    add(series, meta, "mate", "Mate Back", "RB", "DEN",
        [row(w, "DEN", targets=2, carries=8, ppg=8.0, snap=45.0)
         for w in range(1, 11)])
    add(series, meta, "tok", "Real Return", "RB", "DEN",
        [row(w, "DEN", targets=4, carries=16, ppg=14.0, snap=65.0,
             rush_yd=75.0, rec_yd=25.0) for w in range(1, 8)]
        + [row(8, "DEN", targets=4, carries=15, ppg=13.0, snap=62.0,
               rush_yd=70.0, rec_yd=24.0),
           row(10, "DEN", targets=2, carries=8, ppg=6.0, snap=40.0,
               rush_yd=30.0, rec_yd=10.0)])
    board = pm.compute_panic_board(series, meta, 2026, 10)
    assert all("token" not in (e.get("detail") or "")
               for e in board["excluded"] if e["player_id"] == "tok")


def test_relax_anchor_requires_circumstance():
    def build(wr2_recent_ppg):
        series, meta = {}, {}
        add(series, meta, "qb", "QB BUF", "QB", "BUF",
            [row(w, "BUF", pass_att=32, ppg=20.0, snap=100.0,
                 pass_yd=250.0) for w in range(1, 10)])
        add(series, meta, "elite", "Calm Elite", "WR", "BUF",
            [row(w, "BUF", targets=11, ppg=20.0, snap=90.0,
                 rec_yd=100.0) for w in range(1, 7)]
            + [row(w, "BUF", targets=11, ppg=13.0, snap=90.0,
                   rec_yd=95.0) for w in range(7, 10)])
        add(series, meta, "wr2", "Second WR", "WR", "BUF",
            [row(w, "BUF", targets=6, ppg=9.0, snap=70.0, rec_yd=50.0)
             for w in range(1, 7)]
            + [row(w, "BUF", targets=6, ppg=wr2_recent_ppg, snap=70.0,
                   rec_yd=50.0) for w in range(7, 10)])
        return pm.compute_panic_board(series, meta, 2026, 9)

    # Offense fine (team ratio 0.86): the elite's slide is unexplained,
    # so there is no weather to relax about. No anchor.
    board = build(9.0)
    assert all(r["player_id"] != "elite" for r in board["rows"])
    # Offense slumping with him (team ratio 0.74): the slide is
    # circumstance-explained and his efficiency is intact. Anchor.
    board = build(3.0)
    rows = {r["player_id"]: r for r in board["rows"]}
    assert rows["elite"]["band"] == "Relax"


def test_grading_hit_against_tier_baseline():
    series, meta = {}, {}
    filler_qb(series, meta, "GB", weeks=range(1, 13))
    add(series, meta, "victim", "Graded Victim", "WR", "GB",
        [row(w, "GB", targets=9, ppg=10.0, snap=80.0) for w in range(1, 10)]
        + [row(w, "GB", targets=4, ppg=7.0, snap=60.0) for w in range(10, 13)])
    for i in range(6):
        team = f"G{i}"
        filler_qb(series, meta, team, weeks=range(1, 13))
        add(series, meta, f"peer{i}", f"Peer {i}", "WR", team,
            [row(w, team, targets=8, ppg=10.0, snap=78.0) for w in range(1, 10)]
            + [row(w, team, targets=8, ppg=9.5, snap=78.0) for w in range(10, 13)])
    board = {"season": 2026, "week": 9, "excluded": [], "rows": [{
        "player_id": "victim", "name": "Graded Victim", "team": "GB",
        "position": "WR", "score": 6, "band": "Worry",
        "band_class": "pm-worry", "evidence": [],
        "fields": {"baseline_ppg": 10.0},
    }]}
    grades = pm.grade_board_rows(board, series, meta)
    g = grades[0]
    assert g["outcome"] == "hit"
    assert g["decline_pct"] == pytest.approx(-0.30, abs=0.01)


def test_render_uses_shared_board_markup_without_emdash():
    board = {"season": 2026, "week": 10, "excluded": [], "rows": [{
        "player_id": "x", "name": "Some Back", "team": "LV",
        "position": "RB", "score": 8, "band": "Panic",
        "band_class": "pm-panic",
        "evidence": ["Carries 19 a game through Week 7, 6 a game over the last three."],
        "fields": {},
    }]}
    body = pm.render_board_body(board)
    assert 'class="pm-row pm-panic"' in body
    assert 'class="pm-num">8<' in body
    assert "—" not in body


class _FakeCursor:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def executemany(self, sql, payload):
        for row in payload:
            key = (row[0], row[1], row[2])
            self.store.setdefault(key, row)


class _FakeConn:
    def __init__(self, store):
        self.store = store

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def cursor(self):
        return _FakeCursor(self.store)

    def execute(self, sql, params=()):
        if "CREATE TABLE" in sql:
            return _FakeResult([])
        season, week = params
        rows = []
        for (s, w, pid), r in sorted(self.store.items()):
            if s == season and w == week:
                rows.append({
                    "player_id": r[2], "player_name": r[3], "team": r[4],
                    "position": r[5], "score": r[6], "band": r[7],
                    "evidence": _json(r[8]), "fields": _json(r[9]),
                    "excluded_reason": r[10],
                })
        return _FakeResult(rows)

    def commit(self):
        pass


class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


def _json(v):
    import json
    return json.loads(v) if isinstance(v, str) else v


def test_snapshot_roundtrip_first_write_wins(monkeypatch):
    from dashboard_services import claims_history
    store = {}
    monkeypatch.setattr(claims_history, "_get_conn",
                        lambda: _FakeConn(store))
    monkeypatch.setattr(claims_history, "_PANIC_TABLES_READY", True)
    board = {"season": 2026, "week": 10,
             "rows": [{"player_id": "x", "name": "Some Back", "team": "LV",
                       "position": "RB", "score": 8, "band": "Panic",
                       "evidence": ["evidence line"], "fields": {"a": 1}}],
             "excluded": [{"player_id": "y", "name": "Hurt Back",
                           "team": "LV", "position": "RB",
                           "reason": "injured", "detail": "status Out"}]}
    assert claims_history.record_panic_board(board) is True
    loaded = claims_history.load_panic_board(2026, 10)
    assert loaded["rows"][0]["player_id"] == "x"
    assert loaded["rows"][0]["score"] == 8
    assert loaded["excluded"][0]["reason"] == "injured"
    # A regenerated board with a different score must not overwrite.
    board["rows"][0]["score"] = 3
    assert claims_history.record_panic_board(board) is True
    assert claims_history.load_panic_board(2026, 10)["rows"][0]["score"] == 8
