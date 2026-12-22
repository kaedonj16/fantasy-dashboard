"""Fill-in floor derivation (Kaedon, 2026-12-21): the
``rb_touch_lead_pid`` marker derive_start_sit_inputs stamps on RB
entries.

The marker names the room's touch lead under the floor's
definition — most touches (carries + targets) over his OWN prior 3
played games, at least 20 — and lands only on the OTHER RBs in the
room: the lead himself carries no marker, a room whose best total
is under 20 has no lead and no markers, and no other position is
ever marked (the backtest's collateral assertion: QB / WR / TE rows
numerically identical). The player-games window is the point: a
lead who missed the last two weeks is still the lead on the
strength of his last 3 appearances.
"""
import json

from data_building import start_score_bundle as ssb


def _write_stat_file(tmp_path, season, week, rows):
    p = tmp_path / f"sleeper_stats_s{season}_w{week}.json"
    p.write_text(json.dumps(rows))
    return str(p)


def _rb_line(touches, pts=10.0):
    # touches = rush_att + rec_tgt (the RB usage metric).
    return {"position": "RB", "gp": 1, "off_snp": 40, "pts_ppr": pts,
            "rush_att": touches - 2, "rec_tgt": 2, "rush_yd": 50,
            "rec": 1, "rec_yd": 8}


def _wr_line(targets, pts=10.0):
    return {"position": "WR", "gp": 1, "off_snp": 40, "pts_ppr": pts,
            "rec_tgt": targets, "rec": 3, "rec_yd": 40}


def _derive(tmp_path, monkeypatch, season, weeks, index):
    for w, payload in weeks.items():
        _write_stat_file(tmp_path, season, w, payload)
    monkeypatch.setattr(ssb, "_stat_files",
                        lambda s: [str(tmp_path / f"sleeper_stats_s{s}_w{w}.json")
                                   for w in sorted(weeks)])
    monkeypatch.setattr("utils.utils.load_players_index", lambda: index)
    ssb._DERIVE_CACHE.clear()
    out = ssb.derive_start_sit_inputs(season, dict(ssb.VARIANT_SCORING["ppr"]))
    ssb._DERIVE_CACHE.clear()
    return out


def test_touch_lead_marker_lands_on_the_fillin_only(tmp_path, monkeypatch):
    season = 2026
    lead, fillin, wr = "201", "202", "203"
    # The lead plays weeks 1-3 (12 touches each = 36 over his prior
    # 3 played games) then misses weeks 4-5 entirely. On the
    # player-games window he is still the touch lead; on a
    # team-games window his last-3-team-games total would be 12 and
    # the room would have no lead at all.
    weeks = {
        1: {lead: _rb_line(12), fillin: _rb_line(6), wr: _wr_line(8)},
        2: {lead: _rb_line(12), fillin: _rb_line(6), wr: _wr_line(8)},
        3: {lead: _rb_line(12), fillin: _rb_line(6), wr: _wr_line(8)},
        4: {fillin: _rb_line(14), wr: _wr_line(8)},
        5: {fillin: _rb_line(14), wr: _wr_line(8)},
    }
    index = {lead: {"pos": "RB", "team": "TB"},
             fillin: {"pos": "RB", "team": "TB"},
             wr: {"pos": "WR", "team": "TB"}}
    out = _derive(tmp_path, monkeypatch, season, weeks, index)

    # The fill-in is marked with the (absent) lead.
    assert out[fillin].get("rb_touch_lead_pid") == lead
    # The lead back himself carries no marker.
    assert out[lead].get("rb_touch_lead_pid") is None
    # No other position is ever marked.
    assert out[wr].get("rb_touch_lead_pid") is None


def test_room_under_20_touches_has_no_touch_lead(tmp_path, monkeypatch):
    season = 2026
    top, other = "301", "302"
    # The room's top back totals 6+6+6 = 18 touches over his prior 3
    # played games: under the 20-touch minimum, the room has no
    # established lead, so his teammate is not a fill-in.
    weeks = {w: {top: _rb_line(6), other: _rb_line(4)} for w in (1, 2, 3)}
    index = {top: {"pos": "RB", "team": "NYG"},
             other: {"pos": "RB", "team": "NYG"}}
    out = _derive(tmp_path, monkeypatch, season, weeks, index)

    assert out[other].get("rb_touch_lead_pid") is None
    assert out[top].get("rb_touch_lead_pid") is None


def test_touch_lead_is_per_team_not_league_wide(tmp_path, monkeypatch):
    season = 2026
    a_lead, a_fill = "401", "402"
    b_lead, b_fill = "501", "502"
    weeks = {w: {a_lead: _rb_line(11), a_fill: _rb_line(5),
                 b_lead: _rb_line(9), b_fill: _rb_line(5)}
             for w in (1, 2, 3)}
    index = {a_lead: {"pos": "RB", "team": "DET"},
             a_fill: {"pos": "RB", "team": "DET"},
             b_lead: {"pos": "RB", "team": "MIA"},
             b_fill: {"pos": "RB", "team": "MIA"}}
    out = _derive(tmp_path, monkeypatch, season, weeks, index)

    assert out[a_fill].get("rb_touch_lead_pid") == a_lead
    assert out[b_fill].get("rb_touch_lead_pid") == b_lead
