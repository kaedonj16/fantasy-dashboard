from utils.defensive_matchup_ratings import (
    blend_value,
    rank_team_schedules,
    rank_values,
    rating_cache_key,
    scoring_profile_hash,
    season_weights,
    aggregate_defense_games,
    game_adjustment,
    meaningful_participation,
    normalize_schedule,
    pregame_baseline,
    recency_fpa_multiplier,
)


def test_before_week_one_uses_prior_baseline():
    assert season_weights(0) == (1.0, 0.0)
    assert blend_value(20, 40, 0) == (20.0, "blended")


def test_weeks_one_through_five_use_configured_progression():
    expected = {1: .25, 2: .40, 3: .55, 4: .70, 5: .85}
    for week, current_weight in expected.items():
        prior_weight, actual_current = season_weights(week)
        assert actual_current == current_weight
        value, source = blend_value(10, 20, week)
        assert value == prior_weight * 10 + current_weight * 20
        assert source == "blended"


def test_week_six_onward_is_current_only_and_historical_disables_blend():
    assert season_weights(6) == (0.0, 1.0)
    assert season_weights(18) == (0.0, 1.0)
    assert season_weights(2, blend=False) == (0.0, 1.0)


def test_missing_data_is_never_zero_filled():
    assert blend_value(None, 14, 2) == (14, "current")
    assert blend_value(18, None, 2) == (18, "prior")
    assert blend_value(None, None, 2) == (None, "unavailable")


def test_higher_points_allowed_is_easier_rank():
    ranks, total = rank_values({"A": 12, "B": 24, "C": None})
    assert (ranks, total) == ({"B": 1, "A": 2}, 2)


def test_sos_uses_selected_non_bye_values_not_ordinal_average():
    values = {"D1": 30, "D2": 10, "D3": 19}
    schedules = {
        "A": ["D1", None],       # bye excluded; mean 30
        "B": ["D2", "D3"],      # selected range only; mean 14.5
    }
    result = rank_team_schedules(schedules, values)
    assert result["A"] == (1, 2, 30.0)
    assert result["B"] == (2, 2, 14.5)


def test_cache_key_isolates_season_week_position_and_full_scoring_profile():
    base = rating_cache_key(2026, 2, {"rec": 1, "pass_td": 4}, "QB")
    assert base != rating_cache_key(2025, 2, {"rec": 1, "pass_td": 4}, "QB")
    assert base != rating_cache_key(2026, 3, {"rec": 1, "pass_td": 4}, "QB")
    assert base != rating_cache_key(2026, 2, {"rec": .5, "pass_td": 4}, "QB")
    assert base != rating_cache_key(2026, 2, {"rec": 1, "pass_td": 4}, "RB")


def test_profile_hash_treats_int_and_float_forms_as_the_same_profile():
    # The ratings builder stamps the default profile from {"rec": 1} while
    # app.py looks the default up under {"rec": 1.0}; before numeric
    # normalization those hashed differently and every default read missed.
    assert scoring_profile_hash({"rec": 1}) == scoring_profile_hash({"rec": 1.0})


def test_profile_hash_normalizes_nested_and_listed_numbers():
    int_form = {"rec": 1, "pass": {"td": 4, "yd": 0.04}, "tiers": [1, 2]}
    float_form = {"rec": 1.0, "pass": {"td": 4.0, "yd": 0.04}, "tiers": [1.0, 2.0]}
    assert scoring_profile_hash(int_form) == scoring_profile_hash(float_form)


def test_profile_hash_still_distinguishes_profiles_and_bool_flags():
    assert scoring_profile_hash({"rec": 1}) != scoring_profile_hash({"rec": 0.5})
    assert scoring_profile_hash({"rec": 1}) != scoring_profile_hash(
        {"rec": 1, "bonus_rec_te": 0.5})
    # Bools are flags, not quantities: True must not collapse into 1.
    assert scoring_profile_hash({"flag": True}) != scoring_profile_hash({"flag": 1})


def test_17_5_against_20_8_is_suppression():
    result = game_adjustment(17.5, 20.8)
    assert round(result["points_over_expected"], 1) == -3.3
    assert round(result["adjusted_percent"], 1) == -15.9


def test_baseline_uses_only_supplied_pregame_history_and_never_zero():
    before = [{"fantasy_points": 10, "is_current_season": True},
              {"fantasy_points": 20, "is_current_season": True}]
    expected, reliability = pregame_baseline(before, 12)
    with_future, _ = pregame_baseline(before + [{"fantasy_points": 100, "is_current_season": True}], 12)
    assert expected > 0 and reliability < 1
    assert with_future != expected  # caller controls the strict pregame cut


def test_position_unit_shrinkage_and_schedule_normalization():
    result = aggregate_defense_games([{"actual": 17.5, "expected": 20.8,
                                      "opportunities": 30, "reliability": 1}],
                                     prior_multiplier=1, prior_weight=4)
    assert result["adjusted_multiplier"] < 1
    assert result["confidence"] == "low"
    assert normalize_schedule({"easy": 1.2, "hard": .8}) == {"easy": 100.0, "hard": 0.0}


def test_aggregate_defense_games_zero_reliability_is_unrated_not_a_crash():
    # A defense whose only sample is Week 1 has every reliability at 0;
    # the weighted average has no denominator and must not divide by it.
    result = aggregate_defense_games([{"actual": 10, "expected": 10,
                                       "opportunities": 10, "reliability": 0}],
                                      prior_multiplier=1, prior_weight=4)
    assert result is None


def test_normalize_schedule_is_percentile_not_min_max():
    # Min-max would score b at 97.5 (it sits near the top of the range);
    # percentile scores it at 50 (easier than exactly one of two others).
    scores = normalize_schedule({"a": 1.20, "b": 1.19, "c": 0.80})
    assert scores == {"a": 100.0, "b": 50.0, "c": 0.0}


def test_normalize_schedule_ties_share_and_equal_sets_are_50():
    scores = normalize_schedule({"a": 1.0, "b": 1.0, "c": 0.5})
    assert scores["a"] == scores["b"] == 75.0
    assert scores["c"] == 0.0
    assert normalize_schedule({"a": 1.0, "b": 1.0}) == {"a": 50.0, "b": 50.0}
    assert normalize_schedule({"a": 1.0}) == {"a": 50.0}
    assert normalize_schedule({}) == {}
    assert normalize_schedule({"a": None, "b": 1.0}) == {"b": 50.0}


def test_recency_fpa_multiplier_is_the_plain_season_mean():
    # season_fpa_v3 (claims audit 2026-12-28): no recency weights, no
    # shrinkage -- the multiplier is the season-to-date mean over the
    # league average. A single 20-point game vs a 10-point league
    # average is 2.0x, unshrunk.
    result = recency_fpa_multiplier([20], 10)
    assert result["weighted_fpa"] == 20
    assert result["shrunk_fpa"] == 20
    assert result["raw_fpa"] == 20
    assert result["multiplier"] == 2.0
    assert result["weight_sum"] == 1
    assert result["games"] == 1


def test_recency_fpa_multiplier_does_not_weight_recent_games_more():
    # Order no longer matters: [0, 40] and [40, 0] are the same season.
    recent_hot = recency_fpa_multiplier([0, 40], 20)
    old_hot = recency_fpa_multiplier([40, 0], 20)
    assert recent_hot["multiplier"] == old_hot["multiplier"] == 1.0
    assert recent_hot["weighted_fpa"] == old_hot["weighted_fpa"] == 20


def test_recency_fpa_multiplier_league_average_games_stay_neutral():
    result = recency_fpa_multiplier([20, 20, 20, 20], 20)
    assert result["multiplier"] == 1.0
    assert recency_fpa_multiplier([], 20) is None
    assert recency_fpa_multiplier([20], 0) is None


def test_barely_active_player_is_excluded():
    assert not meaningful_participation({"position": "RB", "carries": 1, "targets": 0, "snaps": 3})
    assert meaningful_participation({"position": "RB", "touches": 3, "snaps": 3})
