"""Room-relative jobs: the resolver unit tests.

Jobs name the role inside a player's own team+position room, from
season-average share and the gap to the next man, floored by the
league-wide score band. These tests drive _room_relative_job /
job_for_player with handcrafted computed dicts so the share/gap/score
legs are exact: the panel shapes are Kaedon's (Lamb 31 vs Pickens 22
is an Alpha room, Golden 28 vs Watson 23 is a 1A/1B pair).
"""
from dashboard_services import player_roles as pr


def _feats(share, opp_pg, games=10, snap=80.0, rec_share=0.0,
           targets=80, carries=0):
    return {"opp_share": share, "opp_per_game": opp_pg,
            "opp": opp_pg * games, "games": games, "snap_pct": snap,
            "rec_share_of_opp": rec_share, "targets": targets,
            "carries": carries}


def _setup(room):
    """room: {pid: (pos, team, share, opp_pg, score)} ->
    (pool, computed)."""
    pool, computed = {}, {}
    for pid, (pos, team, share, opp_pg, score) in room.items():
        pool[pid] = {"pos": pos, "team": team, "name": pid, "series": []}
        computed[pid] = {"feats": _feats(share, opp_pg), "score": score,
                         "axes": {}, "feat_pct": {}}
    return pool, computed


def _job(pid, pool, computed):
    return pr.job_for_player(pid, pool, computed)


# ---------------------------------------------------------------------------
# WR: Alpha gap, shared pair, #2 cap, score-floor conjunction
# ---------------------------------------------------------------------------

def test_wr_alpha_gap_room():
    # Lamb shape: 31 vs 22, a 9-point gap at a 28+ leader share.
    pool, computed = _setup({
        "lead": ("WR", "DAL", 31.0, 11.0, 96.0),
        "second": ("WR", "DAL", 22.0, 8.0, 85.0),
        "third": ("WR", "DAL", 9.0, 3.0, 60.0),
    })
    assert _job("lead", pool, computed) == "Alpha WR1"
    # The #2 is a WR2 in his room however high his score runs.
    assert _job("second", pool, computed) == "WR2"
    assert _job("third", pool, computed) == "WR3"


def test_wr_shared_pair_is_1a_1b():
    # Golden/Watson shape: 28 vs 23, a 5-point gap, both shares high.
    # The 1B outscoring the 1A on the league-wide band changes nothing.
    pool, computed = _setup({
        "lead": ("WR", "GB", 28.0, 9.0, 80.0),
        "second": ("WR", "GB", 23.0, 8.0, 90.0),
    })
    assert _job("lead", pool, computed) == "WR1A"
    assert _job("second", pool, computed) == "WR1B"


def test_wr_alpha_needs_the_score_floor():
    # A 31% leader 11 clear of his #2 whose score sits below the WR1
    # band is not an Alpha: the gates are a conjunction.
    pool, computed = _setup({
        "lead": ("WR", "NYJ", 31.0, 10.0, 62.0),
        "second": ("WR", "NYJ", 20.0, 7.0, 50.0),
    })
    assert _job("lead", pool, computed) == "WR2"


def test_wr_pair_member_needs_the_score_floor():
    # Pair shares, but the #2's score is under the WR1 band: no 1B.
    pool, computed = _setup({
        "lead": ("WR", "GB", 28.0, 9.0, 85.0),
        "second": ("WR", "GB", 23.0, 8.0, 60.0),
    })
    assert _job("lead", pool, computed) == "WR1A"
    assert _job("second", pool, computed) == "WR2"


def test_wr_sole_leader_below_alpha_is_plain_wr1():
    # The only WR1 in his room, but a 24% share is not an Alpha share.
    pool, computed = _setup({
        "lead": ("WR", "NE", 24.0, 8.0, 80.0),
        "second": ("WR", "NE", 15.0, 5.0, 60.0),
    })
    assert _job("lead", pool, computed) == "WR1"
    assert _job("second", pool, computed) == "WR2"


# ---------------------------------------------------------------------------
# RB: Workhorse vs Lead 1A / Committee 1B, clear #2 behind a Workhorse
# ---------------------------------------------------------------------------

def test_rb_workhorse_and_clear_second_is_depth():
    pool, computed = _setup({
        "lead": ("RB", "SF", 45.0, 22.0, 80.0),
        "second": ("RB", "SF", 18.0, 7.0, 70.0),
        "third": ("RB", "SF", 6.0, 3.0, 30.0),
    })
    assert _job("lead", pool, computed) == "Workhorse"
    # A clear #2 behind a Workhorse is not a 1B.
    assert _job("second", pool, computed) == "Depth"
    assert _job("third", pool, computed) == "Depth"


def test_rb_close_top_two_is_1a_1b():
    # Gibbs/Montgomery shape: rates 15 vs 13 per game, no dominance.
    pool, computed = _setup({
        "lead": ("RB", "DET", 40.0, 15.0, 90.0),
        "second": ("RB", "DET", 34.0, 13.0, 75.0),
    })
    assert _job("lead", pool, computed) == "Lead 1A"
    assert _job("second", pool, computed) == "Committee 1B"


def test_rb_top_band_score_still_needs_his_room():
    # A 95 score on the room's #2 (by rate) is not a Workhorse, and
    # behind a dominant lead he is not a 1B either.
    pool, computed = _setup({
        "lead": ("RB", "MIA", 42.0, 22.0, 80.0),
        "second": ("RB", "MIA", 30.0, 10.0, 95.0),
    })
    assert _job("lead", pool, computed) == "Workhorse"
    assert _job("second", pool, computed) == "Depth"


# ---------------------------------------------------------------------------
# TE: Alpha with a clear #2, shared pair
# ---------------------------------------------------------------------------

def test_te_alpha_and_clear_second():
    pool, computed = _setup({
        "lead": ("TE", "ARI", 27.0, 9.0, 95.0),
        "second": ("TE", "ARI", 15.0, 5.0, 80.0),
    })
    assert _job("lead", pool, computed) == "Alpha TE1"
    # A clear #2 behind an Alpha is a Committee TE, never a TE1.
    assert _job("second", pool, computed) == "Committee TE"


def test_te_shared_pair_is_1a_1b():
    pool, computed = _setup({
        "lead": ("TE", "BAL", 22.0, 7.0, 85.0),
        "second": ("TE", "BAL", 18.0, 6.0, 75.0),
    })
    assert _job("lead", pool, computed) == "TE1A"
    assert _job("second", pool, computed) == "TE1B"


# ---------------------------------------------------------------------------
# QB: genuine rotation vs a clear starter
# ---------------------------------------------------------------------------

def _qb_row(week, att, snap):
    return {"week": week, "snap_pct": snap, "snaps": 60, "team_snaps": 65,
            "targets": 0, "receptions": 0, "carries": 0, "touches": 0,
            "target_share": None, "carry_share": None, "ppr_pts": 20.0,
            "rec_yards": 0.0, "rush_yards": 0.0, "pass_att": att,
            "rec_tds": 0, "rush_tds": 0, "pass_tds": 2,
            "rz_targets": 0, "rz_carries": 0}


def _qb_setup(starter_snaps, backup_snaps, starter_att=24, backup_att=13,
              weeks=(1, 2, 3, 4, 5)):
    pool = {
        "starter": {"pos": "QB", "team": "TST", "name": "Starter",
                    "series": [_qb_row(w, starter_att, starter_snaps)
                               for w in weeks]},
        "backup": {"pos": "QB", "team": "TST", "name": "Backup",
                   "series": [_qb_row(w, backup_att, backup_snaps)
                              for w in weeks]},
    }
    computed = {}
    for pid, score in (("starter", 95.0), ("backup", 55.0)):
        feats = pr.player_features(pool[pid]["series"], "QB")
        computed[pid] = {"feats": feats, "score": score,
                         "axes": {}, "feat_pct": {}}
    return pool, computed


def test_qb_genuine_rotation_is_timeshare_for_both():
    # Both men split one job's snaps (65/35) and attempts across the
    # same weeks: neither holds Franchise, both are Timeshare.
    pool, computed = _qb_setup(65.0, 35.0)
    assert _job("starter", pool, computed) == "Timeshare"
    assert _job("backup", pool, computed) == "Timeshare"


def test_qb_clear_starter_not_demoted_by_full_game_backup_rows():
    # Both at ~100% snaps in the same weeks is not a shared job (the
    # backup's full games came in another room): the starter keeps
    # Franchise and the backup keeps his own band.
    pool, computed = _qb_setup(100.0, 100.0, starter_att=35, backup_att=30)
    assert _job("starter", pool, computed) == "Franchise QB1"
    assert _job("backup", pool, computed) == "QB2-Streamer"


def test_qb_mopup_backup_is_not_a_rotation():
    # A backup spelling the starter for a few snaps a week never
    # reaches the attempts-share bar in shared weeks.
    pool, computed = _qb_setup(92.0, 8.0, starter_att=34, backup_att=2)
    assert _job("starter", pool, computed) == "Franchise QB1"
    assert _job("backup", pool, computed) == "QB2-Streamer"
