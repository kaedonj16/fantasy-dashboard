"""Identity guard for name-matched market sources (Antonio Williams case).

Dec 2026: the board served 567.3 (RB8, #17 overall) for Antonio
Williams the journeyman RB (Sleeper 7203, NYG/FA, no production), because
the name-matched second sources (KeepTradeCut / DynastyProcess, which
publish no player id) attached the OTHER Antonio Williams — the
Commanders rookie WR (Sleeper 13301, WAS) — to his record:

  * FC is matched by Sleeper id, so it never covered the RB (fc_val 0).
  * The KTC/DP maps are keyed (name, team); the RB's team leg missed
    (NYG/blank vs WAS), and market_map_lookup's name-only fallback
    returned the WR's read because the name is unique IN THE MAP — the
    fallback cannot see the pool-side duplicate.
  * market_blend_value renormalized onto that stolen read as his only
    coverage, and overmarket_capped saw the stolen read as his market
    consensus, so the phantom guardrail passed him at full value.

The fix: a name-matched read only attaches when the source row's
position agrees with the pool record's position
(identity_checked_value / market_map_lookup_checked), and the phantom
reset's DP coverage check applies the same rule (dp_coverage).
"""
import pytest

from data_building.value_guardrails import identity_checked_value

pytest.importorskip("pandas")
pytest.importorskip("numpy")
pytest.importorskip("requests")  # external_values_scraper imports requests at load
pytest.importorskip("bs4")  # utils.utils (pulled in for DATA_DIR) imports BeautifulSoup
pytest.importorskip("flask")  # utils.utils also imports dashboard_services.api

from data_building import value_model_training as vmt
from data_building.reset_phantom_values import dp_coverage


# ---------------------------------------------------------------
# Pure guardrail helper
# ---------------------------------------------------------------

def test_identity_checked_value_blocks_position_mismatch():
    # The WR's read may not price the RB of the same name.
    assert identity_checked_value(4126.0, "WR", "RB") == 0.0
    assert identity_checked_value(474.0, "WR", "RB") == 0.0


def test_identity_checked_value_allows_position_match():
    assert identity_checked_value(4126.0, "WR", "WR") == 4126.0
    assert identity_checked_value(4126.0, "wr", "WR") == 4126.0


def test_identity_checked_value_unknown_position_cannot_disagree():
    assert identity_checked_value(100.0, "", "RB") == 100.0
    assert identity_checked_value(100.0, None, "RB") == 100.0
    assert identity_checked_value(100.0, "WR", "") == 100.0
    assert identity_checked_value(0.0, "WR", "RB") == 0.0


# ---------------------------------------------------------------
# Checked map lookup (the build-loop attach point)
# ---------------------------------------------------------------

def _williams_maps():
    # The source map holds ONE Antonio Williams: the rookie WR, WAS.
    key = vmt.market_match_key("Antonio Williams", "WAS")
    return {key: 248.0}, {key: "WR"}


def test_checked_lookup_blocks_same_name_different_position_fallback():
    value_map, pos_map = _williams_maps()
    # The RB record: team leg misses (NYG vs WAS), name-only fallback
    # would hand him the WR's read — the checked lookup must not.
    rb_key = vmt.market_match_key("Antonio Williams", "NYG")
    assert vmt.market_map_lookup(value_map, rb_key) == 248.0  # old hole
    assert vmt.market_map_lookup_checked(
        value_map, pos_map, rb_key, "RB") == 0.0
    # A teamless record (free agent) hits the same fallback: blocked.
    fa_key = vmt.market_match_key("Antonio Williams", "")
    assert vmt.market_map_lookup_checked(
        value_map, pos_map, fa_key, "RB") == 0.0


def test_checked_lookup_serves_the_matching_player():
    value_map, pos_map = _williams_maps()
    wr_key = vmt.market_match_key("Antonio Williams", "WAS")
    assert vmt.market_map_lookup_checked(
        value_map, pos_map, wr_key, "WR") == 248.0
    # The WR after a trade (team leg stale): unique-name fallback with
    # agreeing position still resolves.
    moved_key = vmt.market_match_key("Antonio Williams", "DAL")
    assert vmt.market_map_lookup_checked(
        value_map, pos_map, moved_key, "WR") == 248.0


def test_checked_lookup_blocks_exact_key_position_mismatch():
    # Even an exact (name, team) hit may not cross positions: two
    # same-name players can share a team across a season boundary.
    key = vmt.market_match_key("Sam Howell", "WAS")
    value_map = {key: 300.0}
    pos_map = {key: "QB"}
    assert vmt.market_map_lookup_checked(
        value_map, pos_map, key, "WR") == 0.0
    assert vmt.market_map_lookup_checked(
        value_map, pos_map, key, "QB") == 300.0


def test_checked_lookup_shared_name_still_never_guesses():
    m = {
        vmt.market_match_key("Josh Allen", "BUF"): 9000.0,
        vmt.market_match_key("Josh Allen", "JAX"): 500.0,
    }
    pos = {
        vmt.market_match_key("Josh Allen", "BUF"): "QB",
        vmt.market_match_key("Josh Allen", "JAX"): "LB",
    }
    assert vmt.market_map_lookup_checked(
        m, pos, vmt.market_match_key("Josh Allen", "NYJ"), "QB") == 0.0


def test_checked_lookup_missing_from_map_is_zero():
    value_map, pos_map = _williams_maps()
    key = vmt.market_match_key("Nobody Here", "WAS")
    assert vmt.market_map_lookup_checked(
        value_map, pos_map, key, "WR") == 0.0


def test_blend_with_blocked_reads_is_zero_not_a_phantom():
    # With FC absent (id-matched, never covered the RB) and both
    # name-matched reads identity-blocked, the blend is 0 — and the
    # over-market guardrail's no-coverage rule would zero anything the
    # smoothing tried to carry at/above the min-gap stake anyway.
    from data_building.value_guardrails import overmarket_capped
    blended, sec = vmt.market_blend_value(
        0.0, 0.0, 0.0, dp_weight=0.20, position="RB")
    assert blended == 0.0 and sec == 0.0
    assert overmarket_capped(567.3, fc_val=0.0, dp_val=sec) == 0.0


# ---------------------------------------------------------------
# Phantom-reset DP coverage (same rule, served track)
# ---------------------------------------------------------------

def test_dp_coverage_rejects_same_name_different_position():
    by_name = {"antonio williams": {"player": "Antonio Williams",
                                    "pos": "WR", "team": "WAS",
                                    "value_1qb": 474.0, "value_2qb": 385.0}}
    # The RB row gets NO DP coverage from the WR's row...
    assert dp_coverage(by_name, "antonio williams", "RB") == {}
    # ...while the WR row keeps his own.
    assert dp_coverage(by_name, "antonio williams", "WR")["value_1qb"] == 474.0


def test_dp_coverage_unknown_position_and_missing_name():
    by_name = {"some player": {"player": "Some Player", "pos": "",
                               "value_1qb": 10.0}}
    assert dp_coverage(by_name, "some player", "RB")["value_1qb"] == 10.0
    assert dp_coverage(by_name, "absent name", "RB") == {}
