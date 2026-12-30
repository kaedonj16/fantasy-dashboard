"""Composite efficiency scores: BR Rushing Efficiency, RB Creation, RB
Blocking Context, BR Passing Efficiency, BR Receiving Efficiency.

Each score z-scores its legs inside the qualified same-position pool
(population SD, z clipped to +/-2.5), maps the mean z to
100 + 12 * mean(z), and shrinks toward 100 by volume
(vol / (vol + K); K = 50, K = 100 for Passing Efficiency). A player
missing any leg is excluded, never zero-filled.

The RB fixtures below are the real 2026 prototype pools (through Week
16) from the metrics audit, rounded to 4 decimals; the expected scores
are the prototype's own published values (TOP10_2026_V3), so the tests
prove the pipeline port reproduces the prototype on the same inputs.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import data_building.advanced_metrics as am


# ── real 2026 prototype pools ───────────────────────────────────────────────
# (name, carries, rush_success, explosive_run, rush_epa_att, rush_fd_rate,
#  stuffed_rate) as fractions; z-scoring is scale-invariant per leg.
_EFF_POOL = [
    ("Blake Corum", 205, 0.5610, 0.1268, 0.1308, 0.2976, 0.0927),
    ("James Cook", 306, 0.4673, 0.1275, 0.0775, 0.2680, 0.1046),
    ("Chuba Hubbard", 301, 0.4587, 0.1155, 0.1070, 0.2805, 0.1353),
    ("Kenneth Walker III", 243, 0.4733, 0.1235, 0.0562, 0.2840, 0.1440),
    ("Jahmyr Gibbs", 311, 0.4712, 0.1474, 0.0570, 0.2917, 0.2083),
    ("Braelon Allen", 217, 0.4679, 0.1376, -0.0130, 0.2615, 0.1514),
    ("Kyle Monangai", 131, 0.4733, 0.0916, 0.0778, 0.2443, 0.1145),
    ("Samaje Perine", 108, 0.4074, 0.1111, -0.0155, 0.3333, 0.1389),
    ("Christian McCaffrey", 196, 0.4541, 0.1224, 0.0383, 0.2245, 0.1633),
    ("Kyren Williams", 171, 0.4503, 0.0702, 0.0085, 0.2632, 0.1111),
    ("Bucky Irving", 247, 0.4008, 0.0972, 0.0242, 0.2429, 0.1457),
    ("Bijan Robinson", 258, 0.4264, 0.1085, -0.0119, 0.2442, 0.1705),
    ("Jacory Croskey-Merritt", 158, 0.4367, 0.0696, 0.0011, 0.2595, 0.1329),
    ("Jonah Coleman", 138, 0.4203, 0.0725, 0.0047, 0.2464, 0.1304),
    ("Zach Charbonnet", 113, 0.4602, 0.0796, -0.0202, 0.2035, 0.1239),
    ("Tony Pollard", 282, 0.4645, 0.0851, -0.0382, 0.2270, 0.1667),
    ("Cam Skattebo", 177, 0.4124, 0.0960, -0.0727, 0.2316, 0.1356),
    ("Jordan Mason", 127, 0.3937, 0.1181, -0.0788, 0.2362, 0.1575),
    ("Tyler Allgeier", 175, 0.4114, 0.0686, -0.0121, 0.2400, 0.1371),
    ("Rhamondre Stevenson", 185, 0.4324, 0.0757, -0.0081, 0.2270, 0.1622),
    ("Chase Brown", 165, 0.4000, 0.1273, -0.0615, 0.1939, 0.1576),
    ("Kaelon Black", 112, 0.4286, 0.0982, -0.0096, 0.2054, 0.1786),
    ("Javonte Williams", 257, 0.4397, 0.0623, 0.0002, 0.2101, 0.1479),
    ("Ollie Gordon II", 177, 0.3390, 0.1186, -0.0440, 0.2147, 0.1525),
    ("Emanuel Wilson", 168, 0.4048, 0.0774, -0.0464, 0.1964, 0.1250),
    ("Jonathan Taylor", 264, 0.4015, 0.1061, -0.0530, 0.2121, 0.1970),
    ("Aaron Jones", 185, 0.4270, 0.0865, -0.0621, 0.1730, 0.1459),
    ("Omarion Hampton", 227, 0.4141, 0.0925, -0.1011, 0.2115, 0.1850),
    ("D'Andre Swift", 217, 0.3779, 0.0645, -0.0347, 0.2028, 0.1521),
    ("Travis Etienne", 121, 0.4180, 0.0902, -0.0172, 0.1885, 0.2459),
    ("Bhayshul Tuten", 214, 0.4159, 0.0748, -0.0349, 0.1822, 0.1916),
    ("Saquon Barkley", 125, 0.3760, 0.1040, -0.0290, 0.1840, 0.2480),
    ("Jaylen Warren", 212, 0.3821, 0.0802, -0.0642, 0.2123, 0.2170),
    ("Derrick Henry", 260, 0.4176, 0.0843, -0.0854, 0.1877, 0.2184),
    ("Breece Hall", 153, 0.3987, 0.0523, -0.1084, 0.2484, 0.2157),
    ("J.K. Dobbins", 135, 0.3481, 0.0889, -0.0848, 0.1556, 0.1704),
    ("Josh Jacobs", 111, 0.3514, 0.0541, -0.1143, 0.1982, 0.1802),
    ("Woody Marks", 158, 0.3734, 0.0759, -0.1040, 0.1835, 0.2089),
    ("Mike Washington Jr.", 124, 0.3065, 0.1129, -0.1137, 0.1613, 0.2177),
    ("Quinshon Judkins", 159, 0.3459, 0.0566, -0.1400, 0.1761, 0.2075),
    ("Ashton Jeanty", 198, 0.3586, 0.0707, -0.1566, 0.1566, 0.2576),
]

# (name, carries, ryoe_att, yac_per_carry, btk_per_carry, breakaway_pct)
_CRE_POOL = [
    ("Bijan Robinson", 258, 0.9299, 2.3566, 0.0620, 33.72),
    ("Bucky Irving", 247, 0.6505, 2.3401, 0.0688, 33.08),
    ("Jaylen Warren", 212, 0.6108, 2.0425, 0.0943, 32.02),
    ("Braelon Allen", 217, 0.6741, 2.2028, 0.0783, 29.45),
    ("Chuba Hubbard", 301, 1.1312, 2.0066, 0.0598, 33.65),
    ("Kenneth Walker III", 243, 0.9229, 2.2263, 0.0700, 26.69),
    ("Travis Etienne", 121, -0.2295, 2.1074, 0.1074, 33.27),
    ("Saquon Barkley", 125, 0.8157, 2.2560, 0.0400, 36.56),
    ("Jahmyr Gibbs", 311, 1.0369, 1.7098, 0.0385, 36.19),
    ("Kaelon Black", 112, -0.0935, 2.0089, 0.0893, 26.12),
    ("Blake Corum", 205, 1.0629, 1.8780, 0.0439, 26.23),
    ("Tyler Allgeier", 175, 0.3643, 2.0343, 0.0457, 26.30),
    ("Ollie Gordon II", 177, 0.1877, 1.9153, 0.0508, 29.60),
    ("Kyle Monangai", 131, 0.1737, 1.9771, 0.0611, 23.56),
    ("Cam Skattebo", 177, 0.1165, 2.2151, 0.0523, 20.11),
    ("Zach Charbonnet", 113, 0.7636, 1.7788, 0.0442, 23.16),
    ("Tony Pollard", 282, 0.3435, 1.8759, 0.0567, 20.53),
    ("Mike Washington Jr.", 124, 0.1936, 2.0081, 0.0242, 33.99),
    ("Jonathan Taylor", 264, -0.0730, 1.7424, 0.0720, 24.21),
    ("Bhayshul Tuten", 214, -0.3138, 2.1636, 0.0654, 16.90),
    ("James Cook", 306, 0.8686, 1.3627, 0.0392, 29.12),
    ("Samaje Perine", 108, 0.8654, 1.7130, 0.0278, 19.74),
    ("Rhamondre Stevenson", 185, 0.2916, 2.0486, 0.0162, 22.72),
    ("Kyren Williams", 171, 0.2877, 1.7485, 0.0468, 16.34),
    ("Emanuel Wilson", 168, -0.0610, 1.6131, 0.0595, 20.30),
    ("Omarion Hampton", 227, -0.1832, 1.8018, 0.0573, 18.05),
    ("Jordan Mason", 127, -0.1614, 1.8425, 0.0551, 15.75),
    ("Jacory Croskey-Merritt", 158, 0.2344, 1.6456, 0.0380, 23.29),
    ("Christian McCaffrey", 196, 0.2442, 1.9337, 0.0357, 14.42),
    ("Chase Brown", 165, -0.1316, 1.7273, 0.0727, 8.08),
    ("Derrick Henry", 260, -0.0472, 1.9192, 0.0385, 16.43),
    ("Breece Hall", 153, -0.3616, 1.7059, 0.0784, 8.08),
    ("Quinshon Judkins", 159, -0.0842, 1.4654, 0.0692, 12.19),
    ("Ashton Jeanty", 198, -0.2901, 1.7323, 0.0505, 13.96),
    ("J.K. Dobbins", 135, -0.5513, 1.8667, 0.0370, 16.90),
    ("Aaron Jones", 185, -0.3883, 1.5622, 0.0324, 21.68),
    ("D'Andre Swift", 217, -0.4561, 1.6221, 0.0461, 15.21),
    ("Javonte Williams", 257, 0.0145, 1.2957, 0.0389, 15.72),
    ("Jonah Coleman", 138, -0.4941, 1.6957, 0.0362, 7.10),
    ("Woody Marks", 158, -0.4149, 1.3418, 0.0759, 0.00),
    ("Josh Jacobs", 111, -0.6417, 1.2613, 0.0360, 11.01),
]


def _eff_rows():
    return [{
        "player_id": name, "total_carries": car,
        "rushing_success_rate": succ, "explosive_run_rate": expl,
        "rushing_epa_per_att": epa, "rush_first_down_rate": fd,
        "stuffed_rate": stuffed,
    } for name, car, succ, expl, epa, fd, stuffed in _EFF_POOL]


def _cre_rows():
    return [{
        "player_id": name, "total_carries": car,
        "ngs_rush_yards_over_expected_per_att": ryoe,
        "yac_per_carry": yac, "avoided_tackles_per_carry": btk,
        "breakaway_percentage": bw,
    } for name, car, ryoe, yac, btk, bw in _CRE_POOL]


# ── prototype reproduction ──────────────────────────────────────────────────

def test_rushing_efficiency_reproduces_prototype_2026():
    spec = am.COMPOSITE_SPECS["rushing_efficiency_score"]
    scores = am._composite_score_pool(_eff_rows(), spec, 100, 50.0)
    assert len(scores) == 41
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    assert [n for n, _ in ranked[:3]] == [
        "Blake Corum", "James Cook", "Chuba Hubbard"]
    assert ranked[0][1] == pytest.approx(119.4, abs=0.15)
    assert ranked[1][1] == pytest.approx(114.0, abs=0.15)
    assert ranked[2][1] == pytest.approx(112.6, abs=0.15)


def test_rb_creation_reproduces_prototype_2026():
    spec = am.COMPOSITE_SPECS["rb_creation_score"]
    scores = am._composite_score_pool(_cre_rows(), spec, 100, 50.0)
    assert len(scores) == 41
    ranked = sorted(scores.items(), key=lambda kv: -kv[1])
    assert [n for n, _ in ranked[:3]] == [
        "Bijan Robinson", "Bucky Irving", "Jaylen Warren"]
    assert ranked[0][1] == pytest.approx(112.8, abs=0.15)
    # James Cook is the control case: elite blocking context, middling
    # creation. He must stay out of the Creation top half.
    assert scores["James Cook"] < 100.0


# ── pool rules ──────────────────────────────────────────────────────────────

def test_missing_leg_excludes_never_zero_fills():
    rows = _eff_rows()
    rows[0]["rushing_epa_per_att"] = None  # Corum loses a leg
    spec = am.COMPOSITE_SPECS["rushing_efficiency_score"]
    scores = am._composite_score_pool(rows, spec, 100, 50.0)
    assert "Blake Corum" not in scores
    assert len(scores) == 40


def test_volume_gate_excludes_below_threshold():
    rows = _eff_rows()
    rows[0]["total_carries"] = 99  # Corum below the 100-carry gate
    spec = am.COMPOSITE_SPECS["rushing_efficiency_score"]
    scores = am._composite_score_pool(rows, spec, 100, 50.0)
    assert "Blake Corum" not in scores


def test_shrinkage_pulls_small_samples_toward_100():
    spec = am.COMPOSITE_SPECS["rushing_efficiency_score"]
    big = am._composite_score(1.5, 300, 50.0)
    small = am._composite_score(1.5, 100, 50.0)
    assert big > small > 100.0
    assert am._composite_score(None, 300, 50.0) is None


def test_inverted_leg_rewards_lower_values():
    rows = [
        {"player_id": "low_stuffed", "total_carries": 200,
         "rushing_success_rate": 45.0, "explosive_run_rate": 10.0,
         "rushing_epa_per_att": 0.0, "rush_first_down_rate": 25.0,
         "stuffed_rate": 5.0},
        {"player_id": "high_stuffed", "total_carries": 200,
         "rushing_success_rate": 45.0, "explosive_run_rate": 10.0,
         "rushing_epa_per_att": 0.0, "rush_first_down_rate": 25.0,
         "stuffed_rate": 25.0},
        {"player_id": "mid", "total_carries": 200,
         "rushing_success_rate": 45.0, "explosive_run_rate": 10.0,
         "rushing_epa_per_att": 0.0, "rush_first_down_rate": 25.0,
         "stuffed_rate": 15.0},
    ]
    spec = am.COMPOSITE_SPECS["rushing_efficiency_score"]
    scores = am._composite_score_pool(rows, spec, 100, 50.0)
    assert scores["low_stuffed"] > scores["mid"] > scores["high_stuffed"]


def test_receiving_gates_differ_by_position():
    spec = am.COMPOSITE_SPECS["receiving_efficiency_score"]
    assert am._composite_gate(spec, "WR") == 50
    assert am._composite_gate(spec, "TE") == 65


def test_passing_efficiency_uses_stronger_shrinkage():
    spec = am.COMPOSITE_SPECS["passing_efficiency_score"]
    assert spec.get("shrink_k") == 100.0


# ── derived legs ────────────────────────────────────────────────────────────

def test_derived_legs_from_stored_columns(monkeypatch):
    monkeypatch.setattr(am, "_avg_sep_scores_for_season",
                        lambda season: {"p1": 97.0})
    rows = [
        {"player_id": "p1", "position": "RB", "nfl_team": "BUF",
         "total_carries": 200, "explosive_runs_10_plus": 24,
         "avoided_tackles": 10, "rushing_epa_per_att": 0.10,
         "catchable_pass_pct": None},
        {"player_id": "p2", "position": "QB", "nfl_team": "BUF",
         "total_carries": 50, "rushing_epa_per_att": -0.10,
         "catchable_pass_pct": 82.0},
        {"player_id": "p3", "position": "RB", "nfl_team": "MIA",
         "total_carries": 100, "rushing_epa_per_att": 0.0},
    ]
    am._attach_composite_derived_legs(rows, 2026)
    p1, p2, _p3 = rows
    assert p1["explosive_run_rate"] == pytest.approx(12.0)
    assert p1["avoided_tackles_per_carry"] == pytest.approx(0.05)
    # Team rush EPA is the carries-weighted mean over every rusher on the
    # team, QBs included: (0.10*200 + -0.10*50) / 250.
    assert p1["team_rush_epa_per_att"] == pytest.approx(0.06)
    assert p2["team_rush_epa_per_att"] == pytest.approx(0.06)
    # Bad-throw rate is the complement of the stored catchable pass %.
    assert p2["bad_throw_rate"] == pytest.approx(18.0)
    # The separation leg reuses the site's Avg Sep Score pool values.
    assert p1["ngs_avg_sep_score"] == 97.0


# ── registry + weekly capability ────────────────────────────────────────────

def test_registry_entries_present_and_integer_scores():
    for key in ("rushing_efficiency_score", "rb_creation_score",
                "rb_blocking_context", "passing_efficiency_score",
                "receiving_efficiency_score", "explosive_rec_rate"):
        assert key in am.LEADERBOARD_METRICS, key
    for key in am.COMPOSITE_METRICS:
        spec = am.LEADERBOARD_METRICS[key]
        assert spec["integer"] is True
        assert spec["efficiency"] is True
        assert "_" not in spec["desc"]
        assert "—" not in spec["desc"]


def test_blocking_context_desc_says_context_not_skill():
    desc = am.LEADERBOARD_METRICS["rb_blocking_context"]["desc"].lower()
    assert "not his own skill" in desc or "not a grade of the runner" in desc


def test_season_only_scores_are_not_range_capable():
    assert am.COMPOSITE_RANGE_METRICS == {
        "rushing_efficiency_score", "rb_blocking_context",
        "receiving_efficiency_score",
    }
    assert "rb_creation_score" not in am.COMPOSITE_RANGE_METRICS
    assert "passing_efficiency_score" not in am.COMPOSITE_RANGE_METRICS


# ── leaderboards over fake pools ────────────────────────────────────────────

def _fake_season_rows():
    rows = []
    for r in _eff_rows():
        r = dict(r)
        r.update({"position": "RB", "games": 15, "total_receptions": None})
        rows.append(r)
    return rows


def test_season_leaderboard_shape(monkeypatch):
    monkeypatch.setattr(am, "_composite_season_rows",
                        lambda season: _fake_season_rows())
    monkeypatch.setattr(am, "_attach_composite_derived_legs",
                        lambda rows, season: None)
    monkeypatch.setattr(am, "_composite_players_index", lambda: {
        r["player_id"]: {"name": r["player_id"], "team": "BUF"}
        for r in _eff_rows()})
    board = am.get_composite_leaderboard(
        "rushing_efficiency_score", 2026, limit=3)
    assert [r["name"] for r in board] == [
        "Blake Corum", "James Cook", "Chuba Hubbard"]
    top = board[0]
    assert top["value"] == pytest.approx(119.4, abs=0.15)
    assert top["car"] == 205 and top["vol"] == 205
    assert top["position"] == "RB" and top["season"] == 2026


def test_range_leaderboard_scales_gate_with_span(monkeypatch):
    rows = []
    for r in _eff_rows():
        r = dict(r)
        r.update({"position": "RB", "weeks": 4})
        rows.append(r)
    monkeypatch.setattr(am, "_composite_range_rows",
                        lambda season, wf, wt: rows)
    monkeypatch.setattr(am, "_composite_players_index", lambda: {
        r["player_id"]: {"name": r["player_id"], "team": "BUF"}
        for r in _eff_rows()})
    # Weeks 13-16: gate is 40 carries per 4 weeks, so the whole pool
    # (all >= 108 carries) qualifies and Corum still leads.
    board = am.get_composite_range_leaderboard(
        "rushing_efficiency_score", 2026, 13, 16, limit=1)
    assert board and board[0]["name"] == "Blake Corum"
    assert board[0]["weeks"] == 4
    # A 1-week span scales the gate to 10 carries but the pool rows here
    # carry full-range volume, so instead assert the gate math directly:
    # an 18-week span would demand 180 carries.
    board18 = am.get_composite_range_leaderboard(
        "rushing_efficiency_score", 2026, 1, 18, limit=500)
    assert all(r["car"] >= 180 for r in board18)
