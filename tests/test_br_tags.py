"""BR tags (Buy / Fade / Upside Shot): store, gates, grading, freeze.

The tag layer is display-only and frozen per edition; these tests pin
the store semantics (live vs expired, no retroactive season reads),
the tracker-inheritance Buy gate on the real frozen Tracker feed
(the Golden case), the pick grading bands, and the draft-era
snapshot freeze (tag_at_pick, with the pre-migration fallback).
"""
import json
import os
from datetime import date

import pytest

from dashboard_services import br_tags
from utils.br_tag_grading import grade_tag_at_pick, rollup


# ── Store ────────────────────────────────────────────────────────────

def _edition(season=2027, expiry="2027-09-09", calls=None):
    return {
        "edition": f"{season}-preseason", "season": season,
        "asOf": "2027-08-20", "expiry": expiry,
        "calls": calls if calls is not None else [{
            "player_id": "12501", "name": "Matthew Golden",
            "position": "WR", "team": "GB", "verb": "Buy",
            "confidence": "Medium", "evidence": ["inheritance +3.1"],
            "trigger": "a replacement signing",
        }],
    }


@pytest.fixture()
def store(tmp_path, monkeypatch):
    editions = tmp_path / "editions"
    editions.mkdir()
    monkeypatch.setattr(br_tags, "DATA_DIR", str(tmp_path))
    monkeypatch.setattr(br_tags, "EDITIONS_DIR", str(editions))
    monkeypatch.setattr(br_tags, "CURRENT_PATH",
                        str(tmp_path / "current_edition.json"))
    monkeypatch.setattr(br_tags, "LEDGER_PATH",
                        str(tmp_path / "ledger.json"))
    br_tags._cache.update(path=None, mtime=None, edition=None)
    return tmp_path


def _write_current(store, edition):
    (store / "current_edition.json").write_text(json.dumps(edition))
    (store / "editions" / f"{edition['edition']}.json").write_text(
        json.dumps(edition))
    br_tags._cache.update(path=None, mtime=None, edition=None)


def test_live_tag_and_stamp(store, monkeypatch):
    _write_current(store, _edition())
    # The edition's season (2027) has opened its draft season.
    monkeypatch.setattr(br_tags, "current_nfl_season", lambda: 2027)
    tag = br_tags.get_live_tag("12501")
    assert tag["verb"] == "Buy"
    assert tag["edition"] == "2027-preseason"
    assert br_tags.live_tag_map()["12501"]["confidence"] == "Medium"
    assert br_tags.live_edition_stamp()["calls"] == 1
    assert br_tags.get_live_tag("99999") is None


# ── Modal display derivation ─────────────────────────────────────────
# The player modal strip is the redraft treatment of a call. Its
# display block is derived from the frozen record only: Buy reads
# "Target", succession chips belong only to a genuine step-up
# inheritance (the record's own chart line improves; an incumbent
# like Watson gets none), cost figures come from the ADP side of
# the stamp, the dynasty trade-market side never enters the
# block, and the projection dumbbell exists only when a real
# projected positional finish rides the record (the spine's
# expected_rank stamp or its own evidence line, or a
# cost.proj_pos_rank stamp) - never an invented one.

def _watson_call(**over):
    call = {
        "player_id": "8167", "name": "Christian Watson",
        "position": "WR", "team": "GB", "verb": "Buy",
        "confidence": "High",
        "evidence": [
            "As of the 2026 offseason: Romeo Doubs leaves GB, vacating "
            "20.9 opportunity points at WR.",
            "Stage 2 Translation: inheritance +10.5 pts (first in the "
            "inheritance order).",
            "Inheritance of +10.5 opportunity points clears the "
            "position noise band",
            "Costs WR29 (ADP 67); trade-market value 4,455 (WR15)",
        ],
        "trigger": "Changes if the team adds a replacement who "
                   "re-takes the vacated share.",
        "legs": ["tracker_inheritance_summed"],
        "cost": {"adp": 66.6, "cost_rank": 29, "market_value": 4455.0,
                 "market_pos_rank": 15, "market_overall_rank": 27},
    }
    call.update(over)
    return call


def test_display_watson_incumbent_no_succession(store, monkeypatch):
    # The Watson correction (2026-12-29): his frozen inheritance
    # record carries NO chart step-up line - in the tracker feed his
    # chart is WR2 -> WR2, he was Green Bay's lead WR when healthy,
    # ahead of Doubs, not next up behind him. The strip must not
    # dress an incumbent as an heir: no succession chips, no
    # inheritance headline, just the departure fact.
    _write_current(store, _edition(calls=[_watson_call()]))
    _site_season(monkeypatch, 2027)
    tag = br_tags.get_live_tag("8167")
    disp = tag["display"]
    assert disp["verb_label"] == "Target"
    assert disp["succession"] is None
    assert disp["headline"] == "Doubs leaves GB"
    assert "in line for his role" not in disp["headline"]
    assert disp["cost"] == {"adp": 67, "pos_rank": 29, "pos": "WR"}
    assert disp["cost_line"] == "Costs WR29 (ADP 67)"
    # No projected finish rides this frozen record either, so
    # there is no dumbbell to draw - the strip must not invent one.
    assert disp["picture"] is None
    blob = json.dumps(disp)
    assert "trade-market" not in blob
    assert "4,455" not in blob and "4455" not in blob
    assert disp["evidence_clean"] == [
        "As of the 2026 offseason: Romeo Doubs leaves GB, vacating "
        "20.9 opportunity points at WR.",
        "Costs WR29 (ADP 67)",
    ]


def test_display_true_step_up_inheritance_keeps_succession(store,
                                                          monkeypatch):
    # A genuine step-up: the record's own chart line shows the heir
    # improving into the opened room (RB3 -> RB2). Succession and
    # the inheritance headline are his.
    call = {
        "player_id": "12501", "name": "Bhayshul Tuten",
        "position": "RB", "team": "JAX", "verb": "Buy",
        "confidence": "Medium",
        "evidence": [
            "As of the 2026 offseason: Travis Etienne leaves JAX, "
            "vacating 35.0 opportunity points at RB.",
            "Stage 2 Translation: inheritance +17.5 pts (first in "
            "the inheritance order).",
            "His chart role steps up into the opened room: Bhayshul "
            "Tuten representative 2025 chart RB3 -> RB2 among the "
            "remaining room.",
            "Costs RB26 (ADP 62); trade-market value 4,455 (RB15)",
        ],
        "trigger": "Changes if the team adds a replacement.",
        "legs": ["tracker_inheritance_summed"],
        "cost": {"adp": 61.7, "cost_rank": 26},
    }
    _write_current(store, _edition(calls=[call]))
    _site_season(monkeypatch, 2027)
    disp = br_tags.get_live_tag("12501")["display"]
    assert disp["succession"] == {
        "out_name": "Travis Etienne", "out_team": "JAX",
        "heir_name": "Bhayshul Tuten", "order": "first"}
    assert disp["headline"] == (
        "Etienne leaves JAX - first in line for his role")


def test_display_flat_chart_line_is_not_a_step_up(store, monkeypatch):
    # A chart line that does not improve (WR2 -> WR2) establishes
    # no step-up even when the generation text says "steps up":
    # the numbers in the record are what count.
    call = _watson_call()
    call["evidence"] = call["evidence"][:2] + [
        "His chart role steps up into the opened room: Christian "
        "Watson representative 2025 chart WR2 -> WR2 among the "
        "remaining room.",
    ] + call["evidence"][2:]
    _write_current(store, _edition(calls=[call]))
    _site_season(monkeypatch, 2027)
    disp = br_tags.get_live_tag("8167")["display"]
    assert disp["succession"] is None
    assert disp["headline"] == "Doubs leaves GB"


def test_display_watson_v2_spine_injury_discount(store, monkeypatch):
    # Watson's v2 shape (spine engine): a spine_gap call whose
    # situation leg is the injury discount. The record stamps the
    # spine's expected rank at top level and spells it in the
    # first evidence line - the dumbbell lights up with the real
    # numbers (Proj WR26 vs price WR29, +3 spots), the headline is
    # the injury-discount shape, and there is no succession.
    call = {
        "player_id": "8167", "name": "Christian Watson",
        "position": "WR", "team": "GB", "verb": "Buy",
        "confidence": "High",
        "evidence": [
            "BR projects WR26 (16.4 PPG) against a WR29 price "
            "(ADP 67): a 3-spot gap",
            "Missed 6 games in 2026; in the 11 he played he "
            "produced 17.9 PPG, WR9 by rate",
            "He is priced WR29, below the WR9 level he produced "
            "at when he played: the price carries the missed "
            "time, not the level",
        ],
        "trigger": "Changes if he is not a full participant when "
                   "camp opens.",
        "legs": ["spine_gap", "injury_discount"],
        "cost": {"adp": 66.6, "cost_rank": 29},
        "gap": 3, "expected_rank": 26, "price_rank": 29,
    }
    _write_current(store, _edition(calls=[call]))
    _site_season(monkeypatch, 2027)
    disp = br_tags.get_live_tag("8167")["display"]
    assert disp["succession"] is None
    assert disp["headline"] == "Produced WR9 by rate - priced WR29"
    assert disp["picture"] == {
        "proj_rank": 26, "adp_rank": 29, "adp": 67, "spots": 3}


def test_display_spine_evidence_line_alone_stamps_picture(store,
                                                          monkeypatch):
    # Even without the top-level stamp, the spine's own first
    # evidence line is a real record field: the picture derives
    # from it, never from a guess.
    call = {
        "player_id": "999", "name": "Spine Only", "position": "WR",
        "team": "GB", "verb": "Buy", "confidence": "Medium",
        "evidence": [
            "BR projects WR26 (16.4 PPG) against a WR29 price "
            "(ADP 67): a 3-spot gap",
        ],
        "trigger": "Changes if his ADP rises.",
        "legs": ["spine_gap", "team_context"],
        "cost": {"adp": 66.6, "cost_rank": 29},
    }
    _write_current(store, _edition(calls=[call]))
    _site_season(monkeypatch, 2027)
    disp = br_tags.get_live_tag("999")["display"]
    assert disp["picture"] == {
        "proj_rank": 26, "adp_rank": 29, "adp": 67, "spots": 3}
    assert disp["headline"] == "Projects WR26 - priced WR29"


def test_display_picture_only_with_real_projection(store, monkeypatch):
    call = _watson_call()
    call["cost"] = {**call["cost"], "proj_pos_rank": 18}
    _write_current(store, _edition(calls=[call]))
    _site_season(monkeypatch, 2027)
    disp = br_tags.get_live_tag("8167")["display"]
    assert disp["picture"] == {
        "proj_rank": 18, "adp_rank": 29, "adp": 67, "spots": 11}


def test_display_injury_discount_headline(store, monkeypatch):
    call = {
        "player_id": "345", "name": "Aaron Rodgers", "position": "QB",
        "team": "PIT", "verb": "Buy", "confidence": "Medium",
        "evidence": [
            "Missed 8 games in 2026; in the 10 he played he produced "
            "15.5 PPG, QB19 by rate",
            "Costs QB29 (ADP 229); trade-market value 112 (QB56)",
        ],
        "trigger": "Changes if he signs as a backup.",
        "legs": ["injury_discount"],
        "cost": {"adp": 228.8, "cost_rank": 29, "market_value": 112.0,
                 "market_pos_rank": 56, "market_overall_rank": 328},
    }
    _write_current(store, _edition(calls=[call]))
    _site_season(monkeypatch, 2027)
    disp = br_tags.get_live_tag("345")["display"]
    assert disp["headline"] == "Produced QB19 by rate - priced QB29"
    assert disp["succession"] is None
    assert disp["picture"] is None


def _step_up_call(**over):
    call = {
        "player_id": "12501", "name": "Bhayshul Tuten",
        "position": "RB", "team": "JAX", "verb": "Buy",
        "confidence": "Medium",
        "evidence": [
            "As of the 2026 offseason: Travis Etienne leaves JAX, "
            "vacating 35.0 opportunity points at RB.",
            "Stage 2 Translation: inheritance +17.5 pts (first in "
            "the inheritance order).",
            "His chart role steps up into the opened room: Bhayshul "
            "Tuten representative 2025 chart RB3 -> RB2 among the "
            "remaining room.",
            "Costs RB26 (ADP 62)",
        ],
        "trigger": "Changes if the team adds a replacement.",
        "legs": ["tracker_inheritance_summed"],
        "cost": {"adp": 61.7, "cost_rank": 26, "proj_pos_rank": 18},
    }
    call.update(over)
    return call


def test_expired_record_carries_no_live_framing(store, monkeypatch):
    # A superseded/expired record is history, never a live call:
    # even a record shaped like a full live strip (proven step-up
    # succession + a real projection stamp) must reach the
    # renderer with its live picture fields cleared and the
    # history flag set. (The Watson r6 case, 2026-12-29.)
    _write_current(store, _edition(expiry="2020-09-09",
                                   calls=[_step_up_call()]))
    _site_season(monkeypatch, 2027)
    record = br_tags.tag_record("12501")
    assert record["state"] == "expired"
    disp = record["display"]
    assert disp["history"] is True
    assert disp["succession"] is None
    assert disp["picture"] is None


def test_live_record_keeps_full_live_framing(store, monkeypatch):
    _write_current(store, _edition(calls=[_step_up_call()]))
    _site_season(monkeypatch, 2027)
    record = br_tags.tag_record("12501")
    assert record["state"] == "live"
    disp = record["display"]
    assert not disp.get("history")
    assert disp["succession"]["out_name"] == "Travis Etienne"
    assert disp["picture"] == {
        "proj_rank": 18, "adp_rank": 26, "adp": 62, "spots": 8}


def test_display_receiving_led_fade_headline(store, monkeypatch):
    call = {
        "player_id": "9224", "name": "Chase Brown", "position": "RB",
        "team": "CIN", "verb": "Fade", "confidence": "High",
        "evidence": [
            "Receiving drove 60% of his PPR production; the rushing "
            "profile does not support the price",
            "Costs RB8 (ADP 14); trade-market value 2,779 (RB20); a "
            "top-tier price on a receiving-led profile",
        ],
        "trigger": "Changes if his rushing role jumps in camp.",
        "legs": ["receiving_led_role"],
        "cost": {"adp": 13.8, "cost_rank": 8, "market_value": 2779.0,
                 "market_pos_rank": 20, "market_overall_rank": 60},
    }
    _write_current(store, _edition(calls=[call]))
    _site_season(monkeypatch, 2027)
    disp = br_tags.get_live_tag("9224")["display"]
    assert disp["verb_label"] == "Fade"
    assert disp["headline"] == "Priced RB8 on receiving-led production"
    assert disp["evidence_clean"][-1] == (
        "Costs RB8 (ADP 14); a top-tier price on a receiving-led profile")


def test_expired_edition_is_not_live_but_stays_on_record(store, monkeypatch):
    _write_current(store, _edition(expiry="2020-09-09"))
    # Its season's draft window did open (gate is about the season,
    # not the expiry): the historical record stays readable.
    monkeypatch.setattr(br_tags, "current_nfl_season", lambda: 2027)
    assert br_tags.get_live_tag("12501") is None
    assert br_tags.live_edition_stamp() is None
    record = br_tags.tag_record("12501")
    assert record["verb"] == "Buy"
    assert record["state"] == "expired"
    by_season = br_tags.tag_for_season("12501", 2027)
    assert by_season["verb"] == "Buy"
    assert br_tags.tag_for_season("12501", 2026) is None


def test_no_edition_fails_open(store):
    assert br_tags.load_current_edition() is None
    assert br_tags.get_live_tag("12501") is None
    assert br_tags.live_tag_map() == {}


# ── Draft-season surfacing gate ──────────────────────────────────────
# Editions are forward-looking calls about their own season, made
# months ahead (the 2027 edition is generated in December 2026).
# Nothing surfaces until that season's draft season opens, which the
# gate reads off the site's current NFL season (Sleeper state). The
# data side (freeze, ledger, tag_at_pick source) is never gated.

def _site_season(monkeypatch, season):
    monkeypatch.setattr(br_tags, "current_nfl_season", lambda: season)


def test_gate_closed_hides_next_season_edition(store, monkeypatch):
    _write_current(store, _edition())  # 2027 edition, site still on 2026
    _site_season(monkeypatch, 2026)
    edition = br_tags.load_current_edition()
    assert br_tags.edition_surface_open(edition) is False
    # Every serving read returns exactly the no-call shape.
    assert br_tags.get_live_tag("12501") is None
    assert br_tags.live_tag_map() == {}
    assert br_tags.live_edition_stamp() is None
    assert br_tags.tag_record("12501") is None
    assert br_tags.tag_for_season("12501", 2027) is None


def test_gate_opens_when_site_season_reaches_edition_season(store,
                                                            monkeypatch):
    _write_current(store, _edition())
    _site_season(monkeypatch, 2027)
    assert br_tags.edition_surface_open(
        br_tags.load_current_edition()) is True
    assert br_tags.get_live_tag("12501")["verb"] == "Buy"
    assert br_tags.live_tag_map()["12501"]["verb"] == "Buy"
    assert br_tags.live_edition_stamp()["edition"] == "2027-preseason"
    assert br_tags.tag_record("12501")["state"] == "live"


def test_gate_is_per_edition_season(store, monkeypatch):
    _write_current(store, _edition())  # current: 2027, gated at 2026
    old = _edition(season=2026, expiry="2026-09-10", calls=[{
        "player_id": "77001", "name": "Old Timer", "position": "RB",
        "team": "TB", "verb": "Fade", "confidence": "High",
        "evidence": ["TD-led"], "trigger": "role growth",
    }])
    (store / "editions" / "2026-preseason.json").write_text(
        json.dumps(old))
    _site_season(monkeypatch, 2026)
    # The 2026 edition's season opened: its expired record still reads.
    record = br_tags.tag_record("77001")
    assert record["verb"] == "Fade"
    assert record["state"] == "expired"
    # The 2027 edition's season has not: no record at all.
    assert br_tags.tag_record("12501") is None


def test_surface_from_pin_is_authoritative(store, monkeypatch):
    ed = _edition()
    ed["surface_from"] = "2027-07-01"
    _write_current(store, ed)
    _site_season(monkeypatch, 2027)  # season reached, pin not yet
    assert br_tags.edition_surface_open(ed, today=date(2027, 6, 30)) \
        is False
    assert br_tags.edition_surface_open(ed, today=date(2027, 7, 1)) \
        is True
    # A pin in the past opens even before the site season rolls.
    ed2 = _edition()
    ed2["surface_from"] = "2026-01-01"
    _site_season(monkeypatch, 2026)
    assert br_tags.edition_surface_open(ed2, today=date(2026, 6, 1)) \
        is True


def test_preview_override_opens_the_gate(store, monkeypatch):
    _write_current(store, _edition())
    _site_season(monkeypatch, 2026)
    assert br_tags.get_live_tag("12501", preview=True)["verb"] == "Buy"
    assert br_tags.live_tag_map(preview=True)["12501"]["verb"] == "Buy"
    assert br_tags.live_edition_stamp(preview=True)["calls"] == 1
    assert br_tags.tag_record("12501", preview=True)["state"] == "live"
    # The env flag opens it for every serving read on the deployment.
    monkeypatch.setenv(br_tags.PREVIEW_ENV, "1")
    assert br_tags.preview_enabled() is True
    assert br_tags.get_live_tag("12501")["verb"] == "Buy"
    monkeypatch.setenv(br_tags.PREVIEW_ENV, "0")
    assert br_tags.preview_enabled() is False
    assert br_tags.get_live_tag("12501") is None


def test_gate_never_blocks_the_data_side(store, monkeypatch):
    import dashboard_services.br_tag_edition as gen
    _site_season(monkeypatch, 2026)  # gate closed throughout
    result = gen.write_edition(_edition())
    assert result["ledger_added"] == 1
    # Freezing published to the store and the ledger while gated...
    assert br_tags.load_current_edition()["season"] == 2027
    assert br_tags.load_edition("2027-preseason")["calls"]
    assert len(br_tags.load_ledger()["entries"]) == 1
    # ...and the tag_at_pick source (draft crawler) still reads it.
    assert br_tags.edition_tag_map_for_season(2027)["12501"]["verb"] \
        == "Buy"
    # But nothing surfaces.
    assert br_tags.get_live_tag("12501") is None


def test_board_payload_is_quiet_while_gated(store, monkeypatch):
    from dashboard_services import league_players_board as lpb
    _write_current(store, _edition())
    _site_season(monkeypatch, 2026)
    player = {"id": "12501", "name": "Matthew Golden",
              "position": "WR", "value": 5000}
    row = lpb.slim_board_player(player, is_superflex=False)
    assert "br_tag" not in row
    payload = lpb.slim_board_payload({"players": [player]},
                                     is_superflex=False)
    assert "br_tag_edition" not in payload
    assert "br_tag" not in payload["players"][0]
    # And the same payload carries the tag once the gate opens.
    _site_season(monkeypatch, 2027)
    payload = lpb.slim_board_payload({"players": [player]},
                                     is_superflex=False)
    assert payload["players"][0]["br_tag"]["verb"] == "Buy"
    assert payload["br_tag_edition"]["edition"] == "2027-preseason"


# ── Slim payload attach ──────────────────────────────────────────────

def test_slim_board_player_carries_tag(monkeypatch):
    from dashboard_services import league_players_board as lpb
    monkeypatch.setattr(
        br_tags, "get_live_tag",
        lambda pid: {"verb": "Fade", "confidence": "High",
                     "edition": "2027-preseason", "asOf": "2027-08-20",
                     "evidence": ["TD-led"], "trigger": "role growth",
                     "expiry": "2027-09-09"} if str(pid) == "1" else None)
    player = {"id": "1", "name": "X", "position": "WR", "value": 5000}
    row = lpb.slim_board_player(player, is_superflex=False)
    assert row["br_tag"]["verb"] == "Fade"
    row2 = lpb.slim_board_player(
        {"id": "2", "name": "Y", "position": "RB", "value": 4000},
        is_superflex=False)
    assert "br_tag" not in row2
    drow = lpb.slim_draft_player(player)
    assert drow["br_tag"]["verb"] == "Fade"


def test_td_fade_requires_plausible_decay_corroboration():
    import dashboard_services.br_tag_edition as gen
    base = {"name": "Star", "position": "RB", "team": "T",
            "prod_traits": ["TD-Propped"], "primary": "Volume Play",
            "ppg_rank": 8, "snap_last4_h": 60.0, "snap_h": 61.0,
            "td_oe": 3.0, "tdoe_pct": 0.95}
    # Price-gate inputs under which the call may print: cost RB14
    # (tier 2), TD-adjusted outlook RB30 (tier 3), a full tier below.
    feats = {"p1": {"pos": "RB", "adj_rank": 30}}
    cost, crank = {"p1": 30.0}, {"p1": 14}
    # A -1653% "decline" is a ratio artifact, not corroboration.
    notes = []
    assert gen._fade_from_traits(
        {"p1": {**base, "ppg_decay_h": -16.53}}, notes,
        feats, cost, crank) == []
    assert any("no corroboration" in n for n in notes)
    # A sane fractional decline corroborates.
    calls = gen._fade_from_traits(
        {"p1": {**base, "ppg_decay_h": -0.20}}, [], feats, cost, crank)
    assert len(calls) == 1 and "down 20%" in calls[0]["evidence"][2]
    # The call carries the full current cost stamp.
    assert calls[0]["cost"]["adp"] == 30.0
    assert calls[0]["cost"]["cost_rank"] == 14


def test_store_lives_inside_the_package_not_repo_data():
    # In the deployed containers /app/data is a runtime volume that
    # shadows committed files; an edition stored under repo-root
    # data/ never reaches the running app (proven in the jobs
    # container, 2026-12-28: data/br_tags absent, API returned
    # nulls). The store must ship inside the package, like the
    # Impact Tracker's data.
    from dashboard_services import br_tags
    pkg = os.path.join(os.path.dirname(
        os.path.abspath(br_tags.__file__)), "br_tags_data")
    assert os.path.abspath(br_tags.DATA_DIR) == pkg
    assert os.path.exists(br_tags.CURRENT_PATH)


# ── Tracker inheritance Buy gate (the Golden case) ───────────────────

def test_tracker_inheritance_sums_and_golden_stays_balanced():
    from dashboard_services.br_tag_edition import (
        _buy_from_tracker, tracker_inheritance)
    agg = tracker_inheritance([])
    assert agg["Christian Watson"]["summed_pts"] == pytest.approx(10.5)
    assert agg["Matthew Golden"]["summed_pts"] == pytest.approx(3.1)
    calls = {c["name"]: c for c in _buy_from_tracker([])}
    # Watson's +10.5 clears the WR band (3.29), but his chart rank
    # does not move in the feed: he is an incumbent shape, and
    # since the 2026-12-29 volume curve (incumbents graded at the
    # same-cost baseline at every size) the tracker leg is
    # step-up only - no call, however large the inheritance.
    assert "Christian Watson" not in calls
    # Golden's +3.1 sits inside the band on the only departure in his
    # room: no call. A second departure would sum him over the band.
    assert "Matthew Golden" not in calls
    # A genuine step-up in the same feed still prints.
    assert calls["Zach Charbonnet"]["verb"] == "Buy"


def test_generate_edition_one_tag_per_player(monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "trait_candidates", lambda notes: {})
    edition, _notes = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09",
        stats=_injected_stats_and_cost(gen)[0],
        cost=_injected_stats_and_cost(gen)[1])
    pids = [c["player_id"] for c in edition["calls"]]
    assert len(pids) == len(set(pids))
    assert all(c["verb"] == "Buy" for c in edition["calls"])
    assert len(edition["calls"]) >= 20  # the real Tracker feed's heirs


def _injected_stats_and_cost(gen):
    """Synthetic prior-season stats + redraft cost under which the
    real Tracker heirs clear the v2 Buy gates: strong prior PPG
    (outlook a tier above a mid-round cost), rush-led profiles (so
    the receiving-led Fade leg cannot fire), 20 cheap fillers per
    position ahead of them in the cost ranks."""
    from collections import defaultdict
    index = gen._players_index()
    name_to_id = gen._name_to_id()
    band = gen._tracker_band()
    heirs = {}
    for nm, slot in gen.tracker_inheritance([]).items():
        pos = str(slot.get("position") or "").upper()
        if slot["summed_pts"] >= band.get(pos, 1e9):
            pid = name_to_id.get(gen._norm_name(nm))
            if pid:
                heirs[pid] = pos
    agg, weekly, cost = {}, {}, {}

    def mk(pid, pos, ppg, rec_pts):
        a = defaultdict(float)
        a["gp"] = 16
        a["pts_ppr"] = ppg * 16
        if pos == "QB":
            a["pass_att"] = 500
            a["pass_yd"] = 4000
            a["pass_td"] = 30
        else:
            a["rush_att"] = 220
            a["rush_yd"] = 950
            a["rush_td"] = 9
            a["rec_tgt"] = 50
            a["rec"] = 38
            a["rec_yd"] = (rec_pts - 38 - 18) * 10
            a["rec_td"] = 3
        agg[pid] = a
        weekly[pid] = {w: ppg for w in range(1, 18)}

    by_pos = defaultdict(list)
    for pid, info in index.items():
        p = str((info or {}).get("pos") or "").upper()
        if p in ("QB", "RB", "WR", "TE"):
            by_pos[p].append(str(pid))
    for pos, pids in by_pos.items():
        for i, pid in enumerate(pids[:20]):
            if pid in heirs:
                continue
            cost[pid] = 5.0 + i * 2.0
            mk(pid, pos, 8.0, 40)
    for j, (pid, pos) in enumerate(sorted(heirs.items())):
        cost[pid] = 60.0 + j
        mk(pid, pos, 16.0, 98)
    return (agg, weekly), cost


# ── Logic gates v2 (never obvious) ───────────────────────────────────

def _buy_call(pid="p1", pos="RB", outlook=20.0, summed=None):
    call = {"player_id": pid, "name": "Test Player", "position": pos,
            "verb": "Buy", "outlook_ppg": outlook}
    if summed is not None:
        call["summed_pts"] = summed
        call.pop("outlook_ppg")
    return call


def test_buy_gate_vetoes_elite_cost():
    import dashboard_services.br_tag_edition as gen
    notes = []
    # Gibbs class: ADP 3, positional cost rank 3. No Buy, ever.
    assert not gen.buy_gate(_buy_call(), {}, {"RB": [10.0, 20.0]},
                            {"p1": 3.0}, {"p1": 3}, notes)
    assert any("priced elite" in n for n in notes)


def test_buy_gate_requires_full_tier_disagreement():
    import dashboard_services.br_tag_edition as gen
    dist = {"RB": [float(x) for x in range(4, 40)]}  # prior PPG pool
    # Cost rank 30 = tier 3. Outlook 12 PPG ranks tier 3 in the
    # pool: agreement with the price, no call.
    assert not gen.buy_gate(_buy_call(outlook=12.0), {}, dist,
                            {"p1": 80.0}, {"p1": 30}, [])
    # Outlook 22 PPG ranks tier 2: a full tier above the price.
    call = _buy_call(outlook=22.0)
    assert gen.buy_gate(call, {}, dist, {"p1": 80.0}, {"p1": 30}, [])
    assert call["cost"]["cost_rank"] == 30


def test_buy_gate_blocks_without_cost_or_stats():
    import dashboard_services.br_tag_edition as gen
    assert not gen.buy_gate(_buy_call(), {}, {"RB": [20.0]}, {}, {}, [])
    # Tracker shape: outlook derived from prior PPG + summed delta.
    feats = {"p1": {"ppg": 14.0}}
    dist = {"RB": [float(x) for x in range(4, 40)]}
    assert gen.buy_gate(_buy_call(summed=6.0), feats, dist,
                        {"p1": 80.0}, {"p1": 30}, [])


def _rb_feat(**kw):
    f = {"pos": "RB", "name": "Back", "team": "T", "age": 24.0,
         "gp": 16, "opp": 300, "tds": 10, "yards": 1300, "ppg": 16.0,
         "rec_share": 0.45, "rush_att": 200, "rush_yd": 800,
         "rec_tgt": 80, "rec_yd": 600, "pts_ppr": 256.0,
         "ypc_pct": 0.30, "carry_share": 0.45, "rec_eff_pct": 0.40}
    f.update(kw)
    return f


def test_receiving_led_fade_fires_and_efficiency_vetoes():
    import dashboard_services.br_tag_edition as gen
    feats = {"p1": _rb_feat()}
    calls = gen._fade_from_stats(feats, {}, {"p1": 30.0}, {"p1": 14}, [])
    assert len(calls) == 1 and calls[0]["verb"] == "Fade"
    assert "receiving_led_role" in calls[0]["legs"]
    # Elite receiving efficiency: the production is real, no Fade.
    feats = {"p1": _rb_feat(rec_eff_pct=0.85)}
    notes = []
    assert gen._fade_from_stats(feats, {}, {"p1": 30.0}, {"p1": 14},
                                notes) == []
    assert any("elite receiving efficiency" in n for n in notes)
    # One signal only: no Fade on a popular name.
    feats = {"p1": _rb_feat(ypc_pct=0.80, carry_share=0.80)}
    assert gen._fade_from_stats(feats, {}, {"p1": 30.0}, {"p1": 14},
                                []) == []
    # Not popular: outside the top-2 cost tiers, no Fade.
    feats = {"p1": _rb_feat()}
    assert gen._fade_from_stats(feats, {}, {"p1": 90.0}, {"p1": 40},
                                []) == []


def test_upside_from_stats_gate_v2():
    import dashboard_services.br_tag_edition as gen
    feats = {"p1": _rb_feat(ppg=9.0)}
    weekly = {"p1": {w: 15.0 for w in range(1, 18)}}
    calls = gen._upside_from_stats(feats, weekly, {"p1": 150.0},
                                   {"p1"}, [])
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"
    assert "path_inheritance" in calls[0]["legs"]
    # Gate v2: the tracked-path requirement is gone. The discovery
    # study showed the 6-week flash alone replicates (35.3%
    # starter-level) while flash + path coincided in 2 players in
    # three seasons - the requirement emptied the verb. The flash
    # without any inheritance still calls, without the path leg.
    calls = gen._upside_from_stats(feats, weekly, {"p1": 150.0},
                                   set(), [])
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"
    assert "path_inheritance" not in calls[0]["legs"]
    assert not any("room opened" in e for e in calls[0]["evidence"])
    # Cost inside round 10: not an Upside Shot.
    assert gen._upside_from_stats(feats, weekly, {"p1": 60.0},
                                  {"p1"}, []) == []
    # Gate v2 ceiling: the deep tail (ADP past ~300) is noise -
    # the pool's starter rate there is 4.2% and even elite
    # prospect grades went 0/21. No call at ADP 350.
    assert gen._upside_from_stats(feats, weekly, {"p1": 350.0},
                                  {"p1"}, []) == []


# ── Upside Shot gate v2: prospect crossover (2026-12-29 study) ────
# The population the film gate cannot see: a young player whose
# situation never opened, so no 6-week window exists. Kaedon's own
# prospect grade (top 10% of his draft class at his position)
# plus a 3-week starter-level flash graded 41.8% starter-level
# across six transitions; the grade at top-25% or on low volume
# alone did not separate.

def _prospect_feat(**kw):
    f = {"pos": "WR", "name": "Prospect Shape", "team": "T",
         "age": 23.0, "gp": 10, "opp": 60}
    f.update(kw)
    return f


def _burst_weekly():
    # A 3-week starter-level burst (20 PPG) inside an otherwise
    # quiet season: the best 6-week window (12.5) stays BELOW the
    # WR starter line (13.0), so the film path cannot fire - only
    # the prospect path can.
    w = {wk: 5.0 for wk in range(1, 18)}
    for wk in (1, 2, 3):
        w[wk] = 20.0
    return w


_PROSPECTS = {"p1": {"score": 71.2, "year": 2025, "pct": 0.93}}


def test_upside_from_prospects_fires_on_v2_shape():
    import dashboard_services.br_tag_edition as gen
    feats = {"p1": _prospect_feat()}
    weekly = {"p1": _burst_weekly()}
    # The film path sees nothing here (no 6-week window, no path).
    assert gen._upside_from_stats(feats, weekly, {"p1": 150.0},
                                  set(), []) == []
    calls = gen._upside_from_prospects(feats, weekly, {"p1": 150.0},
                                       _PROSPECTS, [])
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"
    assert "prospect_grade" in calls[0]["legs"]
    assert "flash_window_3wk" in calls[0]["legs"]
    assert calls[0]["cost"]["adp"] == 150.0
    # Grade below the top-10% line: the crossover does not fire
    # (top-25% alone did not separate in the study).
    low = {"p1": {"score": 58.0, "year": 2025, "pct": 0.80}}
    assert gen._upside_from_prospects(feats, weekly, {"p1": 150.0},
                                      low, []) == []
    # No grade on file: no call.
    assert gen._upside_from_prospects(feats, weekly, {"p1": 150.0},
                                      {}, []) == []
    # Grade but no burst: a quiet season at 8 PPG never flashes.
    flat = {"p1": {w: 8.0 for w in range(1, 18)}}
    assert gen._upside_from_prospects(feats, flat, {"p1": 150.0},
                                      _PROSPECTS, []) == []
    # Deep tail: ADP 350 is noise even for an elite grade.
    assert gen._upside_from_prospects(feats, weekly, {"p1": 350.0},
                                      _PROSPECTS, []) == []
    # Cost inside round 10: not an Upside Shot at any grade.
    assert gen._upside_from_prospects(feats, weekly, {"p1": 90.0},
                                      _PROSPECTS, []) == []


def test_prospect_grades_reads_dict_and_tuple_rows(monkeypatch):
    """The app's pooled DB connections return dict rows; a bare
    connection returns tuples. The loader must read both -
    unpacking a dict iterates its keys, which silently emptied
    the map in the first container generation (the path reported
    "no rows" on a full table)."""
    import contextlib

    import dashboard_services.br_tag_edition as gen

    class _Cur:
        def __init__(self, rows):
            self._rows = rows

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def execute(self, *a):
            pass

        def fetchall(self):
            return self._rows

    class _Conn:
        def __init__(self, rows):
            self._rows = rows

        def cursor(self):
            return _Cur(self._rows)

    def fake_get_conn(rows):
        @contextlib.contextmanager
        def _gc(retries=1):
            yield _Conn(rows)
        return _gc

    monkeypatch.setenv("DATABASE_URL", "postgres://fake")
    dict_rows = [
        {"sleeper_id": "a", "prospect_score": 90.0,
         "draft_class_year": 2025, "position": "WR"},
        {"sleeper_id": "b", "prospect_score": 50.0,
         "draft_class_year": 2025, "position": "WR"},
        {"sleeper_id": "c", "prospect_score": 10.0,
         "draft_class_year": 2025, "position": "WR"},
    ]
    monkeypatch.setattr("dashboard_services.db.get_conn",
                        fake_get_conn(dict_rows))
    notes = []
    out = gen.prospect_grades(notes)
    assert out["a"]["pct"] == 1.0 and out["b"]["pct"] > 0.6
    assert out["c"]["pct"] < 0.4 and not notes
    tuple_rows = [("a", 90.0, 2025, "WR"), ("b", 50.0, 2025, "WR"),
                  ("c", 10.0, 2025, "WR")]
    monkeypatch.setattr("dashboard_services.db.get_conn",
                        fake_get_conn(tuple_rows))
    out = gen.prospect_grades([])
    assert out["a"]["pct"] == 1.0 and out["c"]["score"] == 10.0


def test_upside_from_prospects_elite_served_still_vetoes():
    import dashboard_services.br_tag_edition as gen
    feats = {"p1": _golden_feat()}
    weekly = {"p1": _burst_weekly()}
    top = {"p1": {"score": 88.0, "year": 2025, "pct": 0.97}}
    # Golden shape on the new path: elite prospect grade and a
    # real burst, but Kaedon's served values already price him
    # WR9 - the elite-cost veto runs on this path too.
    notes = []
    assert gen._upside_from_prospects(
        feats, weekly, {"p1": 125.0}, top, notes,
        served=_GOLDEN_SERVED) == []
    assert any("upside veto (priced elite" in n for n in notes)
    # Same shape at a genuinely late served price passes.
    cheap = {"p1": {"served_value": 900.0, "served_pos_rank": 49,
                    "served_overall_rank": 180}}
    calls = gen._upside_from_prospects(
        feats, weekly, {"p1": 125.0}, top, [], served=cheap)
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"


# ── Upside Shot elite-cost veto (Kaedon directive, 2026-12-28) ────
# The Upside Shot claim is cost-defined: a player Kaedon's own
# served values already price elite at his position (served
# positional value rank, player_value_history source='model',
# inside the top 12) has graduated out of the claim, whatever his
# redraft ADP or opportunity path says. The Golden shape: WR with
# a late redraft ADP (125) and a real inheritance path, but a
# top-12 served positional rank (his real line: 599.1, WR9,
# OVR 17 on the site's own values).

_GOLDEN_SERVED = {"p1": {"served_value": 599.1, "served_pos_rank": 9,
                         "served_overall_rank": 17}}


def test_upside_elite_cost_veto_threshold():
    import dashboard_services.br_tag_edition as gen
    notes = []
    assert gen.upside_elite_cost_veto(
        "p1", {"p1": {"served_pos_rank": 12}}, notes, "Edge", "WR")
    assert any("priced elite by served value, WR12" in n for n in notes)
    # Rank 13 is outside the elite band: no veto.
    assert not gen.upside_elite_cost_veto(
        "p1", {"p1": {"served_pos_rank": 13}}, [], "Edge", "WR")
    # No served row (or no rank on it): his system does not price
    # him elite, so the veto cannot fire.
    assert not gen.upside_elite_cost_veto("p1", {}, [], "Ghost", "WR")
    assert not gen.upside_elite_cost_veto(
        "p1", {"p1": {"served_value": 10.0}}, [], "Ghost", "WR")


def _golden_feat():
    return {"pos": "WR", "name": "Golden Shape", "team": "GB",
            "age": 24.0, "gp": 16}


def test_upside_from_stats_elite_served_vetoes_golden_shape():
    import dashboard_services.br_tag_edition as gen
    feats = {"p1": _golden_feat()}
    weekly = {"p1": {w: 19.7 for w in range(1, 18)}}
    # Qualifying on every other leg: late redraft ADP, youth, a
    # starter-level 6-week window, and a tracked inheritance path.
    notes = []
    assert gen._upside_from_stats(
        feats, weekly, {"p1": 125.0}, {"p1"}, notes,
        served=_GOLDEN_SERVED) == []
    assert any("upside veto (priced elite" in n for n in notes)
    # The same player shape at a genuinely late served price
    # (WR49) still passes, stamp and all.
    cheap = {"p1": {"served_value": 60.0, "served_pos_rank": 49,
                    "served_overall_rank": 180}}
    calls = gen._upside_from_stats(
        feats, weekly, {"p1": 125.0}, {"p1"}, [], served=cheap)
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"
    assert calls[0]["cost"]["served_pos_rank"] == 49


def test_upside_from_traits_elite_served_vetoes(monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "_startup_adp", lambda notes: {"p1": 150.0})
    result = {"name": "Golden Shape", "position": "WR", "team": "GB",
              "age": 24, "ppg_cur_h": 15.0, "ppg_raw": 10.0,
              "prod_traits": [], "also_earned_traits": []}
    notes = []
    assert gen._upside_from_traits(
        {"p1": result}, notes, served=_GOLDEN_SERVED) == []
    assert any("upside veto (priced elite" in n for n in notes)
    cheap = {"p1": {"served_value": 45.0, "served_pos_rank": 60,
                    "served_overall_rank": 220}}
    calls = gen._upside_from_traits({"p1": result}, [], served=cheap)
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"


def _elite_upside_call(served_pos_rank):
    return {
        "player_id": "p1", "name": "Golden Shape", "position": "WR",
        "team": "GB", "verb": "Upside Shot", "confidence": "Speculative",
        "evidence": ["Costs almost nothing: redraft ADP 125"],
        "trigger": "path closes",
        "cost": {"adp": 125.0, "cost_rank": 49, "served_value": 599.1,
                 "served_pos_rank": served_pos_rank,
                 "served_overall_rank": 17},
        "legs": ["cost_gate", "flash_window", "path_inheritance"],
    }


def test_served_values_ranks_from_snapshot(monkeypatch):
    # The veto and the stamps read Kaedon's own served values:
    # player_value_history source='model', latest snapshot on or
    # before the cost basis date, ranks by the 1QB value column
    # the way the site's own snapshot reader computes them.
    import contextlib
    import dashboard_services.br_tag_edition as gen
    import dashboard_services.db as db

    rows = [
        {"player_id": "p1", "position": "WR", "value": 599.1,
         "redraft_value": 210.0},
        {"player_id": "p2", "position": "WR", "value": 700.0,
         "redraft_value": 260.0},
        {"player_id": "p3", "position": "RB", "value": 800.0,
         "redraft_value": 300.0},
        {"player_id": "p4", "position": "WR", "value": 50.0,
         "redraft_value": 20.0},
        # A draft-pick row valued above everyone: the site's
        # served ranks are player ranks, so it must not enter the
        # map or shift either ranking.
        {"player_id": "pick1", "position": "PICK", "value": 900.0,
         "redraft_value": None},
    ]

    class _Res:
        def __init__(self, one=None, all_=None):
            self._one, self._all = one, all_

        def fetchone(self):
            return self._one

        def fetchall(self):
            return self._all

    class _Conn:
        def execute(self, sql, params=()):
            if "MAX(as_of_date)" in sql:
                assert params == ("2026-12-28",)
                return _Res(one={"d": "2026-12-27"})
            assert params == ("2026-12-27",)
            return _Res(all_=rows)

    @contextlib.contextmanager
    def _fake_conn():
        yield _Conn()

    monkeypatch.setattr(db, "get_conn", _fake_conn)
    notes = []
    served, stamp = gen.served_values(notes, "2026-12-28")
    assert stamp == {"source": "player_value_history (source='model')",
                     "as_of": "2026-12-27"}
    # Golden's real shape on his own numbers: WR9 in a fuller pool;
    # here the three-WR pool puts him WR2 of 3, overall 3rd.
    assert served["p1"]["served_value"] == 599.1
    assert served["p1"]["served_pos_rank"] == 2
    assert served["p1"]["served_overall_rank"] == 3
    assert served["p2"]["served_pos_rank"] == 1
    assert served["p3"]["served_pos_rank"] == 1
    assert served["p4"]["served_pos_rank"] == 3
    assert "pick1" not in served


def test_generate_edition_assembly_vetoes_elite_upside(monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "trait_candidates", lambda notes: {})
    monkeypatch.setattr(gen, "_buy_from_tracker", lambda notes: [])
    # A provider that (hypothetically) skipped the veto: assembly
    # is the choke point and must still drop the elite Upside Shot.
    monkeypatch.setattr(
        gen, "_upside_from_stats",
        lambda *a, **k: [_elite_upside_call(8)])
    edition, notes = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09", stats=({}, {}), cost={})
    assert [c for c in edition["calls"]
            if c["verb"] == "Upside Shot"] == []
    assert any("upside veto at assembly" in n for n in notes)
    # The same call at a non-elite served rank survives assembly.
    monkeypatch.setattr(
        gen, "_upside_from_stats",
        lambda *a, **k: [_elite_upside_call(60)])
    edition2, _ = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09", stats=({}, {}), cost={})
    ups = [c for c in edition2["calls"] if c["verb"] == "Upside Shot"]
    assert len(ups) == 1 and ups[0]["name"] == "Golden Shape"


# ── Price anchoring (Kaedon directive, 2026-12-28 follow-up) ───────

def _fade_call(pid="p1", legs=("td_propped_trait",)):
    return {"player_id": pid, "name": "Fader", "position": "RB",
            "verb": "Fade", "legs": list(legs), "evidence": ["profile"]}


def test_fade_price_gate_blocks_without_cost():
    import dashboard_services.br_tag_edition as gen
    notes = []
    assert not gen.fade_price_gate(
        _fade_call(), {"p1": {"adj_rank": 40}}, {}, {}, {}, notes)
    assert any("no verifiable cost" in n for n in notes)


def test_fade_price_gate_blocks_when_price_agrees_with_outlook():
    import dashboard_services.br_tag_edition as gen
    # Cost RB14 (tier 2), TD-adjusted outlook RB17 (tier 2): the
    # market already prices the flaw. Nothing to fade.
    notes = []
    assert not gen.fade_price_gate(
        _fade_call(), {"p1": {"adj_rank": 17}},
        {"p1": 30.0}, {"p1": 14}, {}, notes)
    assert any("full tier above" in n for n in notes)


def test_fade_price_gate_blocks_cheap_profile():
    import dashboard_services.br_tag_edition as gen
    # Adjusted outlook is deep, but so is the price (RB40): a flawed
    # profile that is already cheap is not a Fade.
    assert not gen.fade_price_gate(
        _fade_call(), {"p1": {"adj_rank": 60}},
        {"p1": 150.0}, {"p1": 40}, {}, [])


def test_fade_price_gate_passes_and_stamps_served():
    import dashboard_services.br_tag_edition as gen
    call = _fade_call()
    served = {"p1": {"served_value": 4321.0, "served_pos_rank": 11,
                     "served_overall_rank": 40}}
    assert gen.fade_price_gate(
        call, {"p1": {"adj_rank": 30}}, {"p1": 30.0}, {"p1": 14},
        served, [])
    assert call["cost"] == {"adp": 30.0, "cost_rank": 14,
                            "served_value": 4321.0,
                            "served_pos_rank": 11,
                            "served_overall_rank": 40}
    assert "full tier below" in call["price_note"]


def test_fade_price_gate_receiving_led_structural_form():
    import dashboard_services.br_tag_edition as gen
    # The Chase Brown form: receiving-led leg, cost tier 1, the
    # TD-adjusted outlook inside the cost tier. The backtest's
    # structural price form passes it; a tier-3 price would not.
    call = _fade_call(legs=("receiving_led_role",))
    assert gen.fade_price_gate(
        call, {"p1": {"adj_rank": 12}}, {"p1": 13.8}, {"p1": 8}, {}, [])
    call2 = _fade_call(legs=("receiving_led_role",))
    assert not gen.fade_price_gate(
        call2, {"p1": {"adj_rank": 12}}, {"p1": 90.0}, {"p1": 30},
        {}, [])


def test_cost_stamp_and_evidence_line():
    import dashboard_services.br_tag_edition as gen
    stamp = gen.cost_stamp(
        "p1", {"p1": 13.8}, {"p1": 8},
        {"p1": {"served_value": 2779.0, "served_pos_rank": 20,
                "served_overall_rank": 55}})
    assert stamp == {"adp": 13.8, "cost_rank": 8,
                     "served_value": 2779.0, "served_pos_rank": 20,
                     "served_overall_rank": 55}
    call = {"position": "RB", "cost": stamp,
            "price_note": "a top-tier price on a receiving-led profile"}
    line = gen._cost_evidence_line(call)
    assert "Costs RB8 (ADP 14)" in line
    assert "BR value 2,779 (RB20)" in line
    assert "receiving-led" in line


def test_generate_edition_every_call_price_stamped(monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "trait_candidates", lambda notes: {})
    edition, _notes = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09",
        stats=_injected_stats_and_cost(gen)[0],
        cost=_injected_stats_and_cost(gen)[1])
    assert edition["costBasis"]["adp_season"] == 2026
    for call in edition["calls"]:
        stamp = call.get("cost") or {}
        assert stamp.get("adp") is not None or \
            stamp.get("startup_adp") is not None
        assert any("ADP" in str(e) for e in call["evidence"])


# ── Grading ──────────────────────────────────────────────────────────

def test_grade_tag_at_pick_bands():
    assert grade_tag_at_pick("Fade", "Bust") == "hit"
    assert grade_tag_at_pick("Fade", "Reach") == "hit"
    assert grade_tag_at_pick("Fade", "As drafted") == "partial"
    assert grade_tag_at_pick("Fade", "Steal") == "miss"
    assert grade_tag_at_pick("Buy", "Steal") == "hit"
    assert grade_tag_at_pick("Buy", "Hit") == "hit"
    assert grade_tag_at_pick("Buy", "As drafted") == "partial"
    assert grade_tag_at_pick("Buy", "Bust") == "miss"
    assert grade_tag_at_pick("Upside Shot", "Steal") == "hit"
    assert grade_tag_at_pick("Upside Shot", "Hit", delta=8) == "hit"
    assert grade_tag_at_pick("Upside Shot", "Hit", delta=2) == "partial"
    assert grade_tag_at_pick("Upside Shot", "Bust") == "miss"
    # No performance verdict yet: pending, never a miss.
    assert grade_tag_at_pick("Fade", None) is None
    assert grade_tag_at_pick("Buy", "Injured") is None


def test_rollup_counts():
    out = rollup([("Buy", "hit"), ("Buy", "miss"), ("Fade", "hit"),
                  ("Buy", None)])
    assert out["Buy"] == {"graded": 2, "hit": 1, "partial": 0,
                          "miss": 1, "hit_rate": 0.5}
    assert out["all"]["graded"] == 3


# ── Draft-era snapshot freeze ────────────────────────────────────────

def test_snapshot_rows_carry_tag_at_pick():
    from utils.draft_snapshot import build_snapshot_rows
    rows = build_snapshot_rows(
        season=2027, draft_type="redraft", is_superflex=False,
        num_teams=12, player_ids=["1", "2"],
        br_tags={"1": {"verb": "Buy", "confidence": "Medium",
                       "edition": "2027-preseason"}})
    assert rows[0]["br_tag_verb"] == "Buy"
    assert rows[0]["br_tag_edition"] == "2027-preseason"
    assert rows[1]["br_tag_verb"] is None


class _FakeCursor:
    def __init__(self, conn):
        self.conn = conn

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def executemany(self, sql, rows):
        self.conn.calls.append(sql)
        if "br_tag_verb" in sql and self.conn.fail_tagged:
            raise RuntimeError("column does not exist")
        self.rowcount = len(rows)


class _FakeConn:
    def __init__(self, fail_tagged):
        self.fail_tagged = fail_tagged
        self.calls = []

    def cursor(self):
        return _FakeCursor(self)

    def execute(self, sql, row):
        self.calls.append(sql)
        if "br_tag_verb" in sql and self.fail_tagged:
            raise RuntimeError("column does not exist")
        return _FakeCursor(self)


def test_snapshot_write_falls_back_before_migration():
    from utils.draft_snapshot import build_snapshot_rows, write_snapshot_rows
    rows = build_snapshot_rows(
        season=2027, draft_type="redraft", is_superflex=False,
        num_teams=12, player_ids=["1", "2"],
        br_tags={"1": {"verb": "Fade", "confidence": "High",
                       "edition": "2027-preseason"}})
    conn = _FakeConn(fail_tagged=True)
    # Pre-migration database: tagged INSERT fails, base INSERT lands.
    assert write_snapshot_rows(conn, rows) == 2
    assert any("br_tag_verb" in sql for sql in conn.calls)
    conn2 = _FakeConn(fail_tagged=False)
    assert write_snapshot_rows(conn2, rows) == 2


# ── Kaedon-definition legs (2026-12-28 pattern study) ──────────────


def _wr_pool_health(target_pid, target):
    """40-WR health pool, PPG 20.0 stepping down 0.25; everyone but
    the target played a full season."""
    health, index = {}, {}
    ppg = 20.0
    for i in range(40):
        pid = f"w{i}"
        index[pid] = {"pos": "WR", "name": f"WR {i}", "team": "T"}
        health[pid] = {"gp": 16, "ppg": ppg, "opp": 120.0, "missed": 2}
        ppg -= 0.25
    index[target_pid] = {"pos": "WR", "name": "Target WR", "team": "T"}
    health[target_pid] = target
    return health, index


def test_injury_discount_buy_watson_shape():
    """Archetype: real role when healthy (WR17 by rate), missed 7+
    games, market prices him a full tier below the healthy level.
    The Buy must fire, with the healthy PPG as the outlook."""
    import dashboard_services.br_tag_edition as be
    health, index = _wr_pool_health(
        "wT", {"gp": 10, "ppg": 16.0, "opp": 95.0, "missed": 8})
    notes = []
    calls = be._buy_from_injury_discount(
        health, index, {"wT": 29}, 2025, notes)
    assert [c["player_id"] for c in calls] == ["wT"]
    call = calls[0]
    assert call["verb"] == "Buy" and call["legs"] == ["injury_discount"]
    assert call["outlook_ppg"] == 16.0
    # And the shared Buy gate agrees with the price: outlook tier 2
    # vs cost tier 3 is the researched one-full-tier discount.
    dist = sorted(h["ppg"] for h in health.values())
    assert be.buy_gate(call, {}, {"WR": dist}, {"wT": 150.0},
                       {"wT": 29}, [])


def test_injury_discount_needs_the_discount():
    """Same injury, no discount (market still prices the healthy
    level): no call. The injury alone is not the edge."""
    import dashboard_services.br_tag_edition as be
    health, index = _wr_pool_health(
        "wT", {"gp": 10, "ppg": 18.0, "opp": 95.0, "missed": 8})
    notes = []
    calls = be._buy_from_injury_discount(
        health, index, {"wT": 11}, 2025, notes)
    assert calls == []
    assert any("did not discount" in n for n in notes)


def test_injury_discount_severe_path_capped_medium():
    """4-7 game season with a starter-rate healthy sample and a
    full-tier discount: fires on the severe path, confidence
    capped at Medium (thin graded n in the study)."""
    import dashboard_services.br_tag_edition as be
    health, index = {}, {}
    for i in range(30):
        pid = f"r{i}"
        index[pid] = {"pos": "RB", "name": f"RB {i}", "team": "T"}
        health[pid] = {"gp": 16, "ppg": 18.0 - 0.3 * i, "opp": 220.0,
                       "missed": 2}
    index["rT"] = {"pos": "RB", "name": "Target RB", "team": "T"}
    health["rT"] = {"gp": 5, "ppg": 21.5, "opp": 62.0, "missed": 13}
    notes = []
    calls = be._buy_from_injury_discount(
        health, index, {"rT": 20}, 2025, notes)
    assert [c["player_id"] for c in calls] == ["rT"]
    assert calls[0].get("confidence_cap") == "Medium"


def test_injury_history_is_not_an_input():
    """Kaedon's ruling: injury history is not a determinator. The
    leg's only inputs are the reference season's health, the
    index, and the current cost - there is no history parameter,
    and a player whose reference season is short fires on the
    same terms whether or not earlier seasons were also short
    (the function cannot see them)."""
    import inspect

    import dashboard_services.br_tag_edition as be
    params = list(inspect.signature(
        be._buy_from_injury_discount).parameters)
    assert params == ["health", "index", "cost_rank", "season",
                      "notes"]
    health, index = _wr_pool_health(
        "wT", {"gp": 9, "ppg": 16.0, "opp": 88.0, "missed": 9})
    calls = be._buy_from_injury_discount(
        health, index, {"wT": 29}, 2025, [])
    assert [c["player_id"] for c in calls] == ["wT"]


def test_season_health_counts_gp_flag_not_points():
    """McCaffrey 2024: 4 real games. The points-based aggregate
    count and the gms_active field both lie; the gp flag does
    not."""
    import dashboard_services.br_tag_edition as be
    notes = []
    health = be.season_health(2024, notes)
    assert health, notes
    index = be._players_index()
    cmc = next(pid for pid, r in index.items()
               if r.get("name") == "Christian McCaffrey")
    assert health[cmc]["gp"] == 4
    assert health[cmc]["missed"] >= 13


def test_chart_transition_parse():
    import dashboard_services.br_tag_edition as be
    step = be._chart_transition(
        ["Stage 1 Role: X representative 2025 chart WR3 -> WR2 "
         "among the remaining room"])
    assert step and step[0] is True and step[1] == 2
    flat = be._chart_transition(
        ["Stage 1 Role: Y representative 2025 chart WR1 -> WR1 "
         "among the remaining room"])
    assert flat and flat[0] is False
    assert be._chart_transition(["no chart here"]) is None


def test_tracker_threshold_depends_on_step_up(monkeypatch):
    """Volume discipline (2026-12-29 curve): stepping-up heirs
    clear the plain band (69.8% historical conversion); incumbents
    get NO call at any size - their graded rate (46.2%) sits on
    the same-cost baseline (43.6%) in every size tranche, so the
    old twice-the-band incumbent route is gone. A marginal
    incumbent at 2.5x the band is exactly the tranche that used
    to print and no longer does."""
    import dashboard_services.br_tag_edition as be
    band = be._tracker_band()["WR"]
    slots = {
        "Step Up": {"summed_pts": 1.2 * band, "position": "WR",
                    "team": "T", "evidence": [], "trigger": None,
                    "events": 1, "step_up": True, "chart_line": "x"},
        "Flat Small": {"summed_pts": 1.5 * band, "position": "WR",
                       "team": "T", "evidence": [], "trigger": None,
                       "events": 1, "step_up": False,
                       "chart_line": None},
        "Flat Big": {"summed_pts": 2.5 * band, "position": "WR",
                     "team": "T", "evidence": [], "trigger": None,
                     "events": 1, "step_up": False, "chart_line": None},
    }
    monkeypatch.setattr(be, "tracker_inheritance",
                        lambda notes: slots)
    monkeypatch.setattr(be, "_name_to_id", lambda: {
        "step up": "p1", "flat small": "p2", "flat big": "p3"})
    calls = be._buy_from_tracker([])
    assert [c["player_id"] for c in calls] == ["p1"]


def test_injury_discount_deep_discount_blocked():
    """Volume discipline (2026-12-29 curve): the Watson shape at
    a moderate discount (rank gap 12) prints; the same shape
    priced 28 ranks under his healthy level does not - past a
    19-rank gap the graded tranche fell under the same-cost
    baseline (28.6% vs 33.5%), because a discount that deep is
    the market pricing information, not missed time."""
    import dashboard_services.br_tag_edition as be
    health, index = _wr_pool_health(
        "wT", {"gp": 10, "ppg": 16.0, "opp": 95.0, "missed": 8})
    # Healthy rank 17 in the fixture pool; cost 29 = gap 12: fires.
    calls = be._buy_from_injury_discount(
        health, index, {"wT": 29}, 2025, [])
    assert [c["player_id"] for c in calls] == ["wT"]
    # Cost 45 = gap 28 (still a full tier-plus discount): blocked
    # by the depth ceiling, with the reason in the notes.
    notes = []
    calls = be._buy_from_injury_discount(
        health, index, {"wT": 45}, 2025, notes)
    assert calls == []
    assert any("discount too deep" in n for n in notes)


def _rb_feat_brown(**over):
    f = {"pos": "RB", "name": "Test RB", "team": "T", "age": 26.0,
         "gp": 14, "opp": 220.0, "tds": 8.0, "rush_td": 2.0,
         "rec_td": 2.0, "yards": 1100.0, "ppg": 13.2,
         "rec_share": 0.595, "rush_att": 165.0, "rush_yd": 668.0,
         "rec_tgt": 77.0, "rec_yd": 349.0, "pts_ppr": 184.7,
         "ypc_pct": 0.46, "carry_share": 0.561, "rec_eff_pct": 0.50,
         "adj_rank": 30}
    f.update(over)
    return f


def test_fade_recalibrated_brown_shape_fires():
    """The 2026 Chase Brown profile: 59.5% receiving-led, below-
    median YPC, 56% carry share, only 2 rushing TDs - no
    sustainable base, so the recalibrated leg still fades him."""
    import dashboard_services.br_tag_edition as be
    feats = {"p1": _rb_feat_brown()}
    notes = []
    calls = be._fade_from_stats(feats, {}, {"p1": 40.0}, {"p1": 8},
                                notes, {})
    assert len(calls) == 1 and calls[0]["verb"] == "Fade"


def test_fade_sustainable_base_vetoes():
    """Same receiving-led shape WITH the base (62% of team
    carries, 8 rushing TDs): the receiving work is a bonus on a
    workload profile - no Fade."""
    import dashboard_services.br_tag_edition as be
    feats = {"p1": _rb_feat_brown(carry_share=0.62, rush_td=8.0)}
    notes = []
    calls = be._fade_from_stats(feats, {}, {"p1": 40.0}, {"p1": 8},
                                notes, {})
    assert calls == []
    assert any("sustainable rushing base" in n for n in notes)


def test_fade_workload_led_and_subthreshold_do_not_fire():
    import dashboard_services.br_tag_edition as be
    workload = {"p1": _rb_feat_brown(rec_share=0.30)}
    assert be._fade_from_stats(workload, {}, {"p1": 40.0},
                               {"p1": 8}, [], {}) == []
    # 44% receiving share with three fragility signals: below the
    # recalibrated 0.45 entry, no call.
    sub = {"p1": _rb_feat_brown(rec_share=0.44, ypc_pct=0.30, age=29.0,
                          carry_share=0.50)}
    assert be._fade_from_stats(sub, {}, {"p1": 40.0}, {"p1": 8},
                               [], {}) == []
def test_api_br_tag_route_respects_the_gate(store, monkeypatch):
    flask = pytest.importorskip("flask")
    from routes.br_tags_bp import br_tags_bp
    _write_current(store, _edition())
    _site_season(monkeypatch, 2026)
    app = flask.Flask(__name__)
    app.register_blueprint(br_tags_bp)
    client = app.test_client()
    # Gate closed: the modal API returns the no-call shape.
    assert client.get("/api/br-tag/12501").get_json() == {
        "tag": None, "edition": None}
    # Gate open: the record and the edition stamp come back.
    _site_season(monkeypatch, 2027)
    body = client.get("/api/br-tag/12501").get_json()
    assert body["tag"]["verb"] == "Buy"
    assert body["tag"]["state"] == "live"
    assert body["edition"]["edition"] == "2027-preseason"
    # Preview env flag reopens a closed gate on this deployment.
    _site_season(monkeypatch, 2026)
    monkeypatch.setenv(br_tags.PREVIEW_ENV, "1")
    body = client.get("/api/br-tag/12501").get_json()
    assert body["tag"]["verb"] == "Buy"


def test_generate_edition_surface_from_pin(monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "trait_candidates", lambda notes: {})
    stats, cost = _injected_stats_and_cost(gen)
    pinned, _ = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09", stats=stats, cost=cost,
        surface_from="2027-07-01")
    assert pinned["surface_from"] == "2027-07-01"
    # The pin governs the gate even when the site season has rolled.
    assert br_tags.edition_surface_open(
        pinned, today=date(2027, 6, 30)) is False
    assert br_tags.edition_surface_open(
        pinned, today=date(2027, 7, 1)) is True
    unpinned, _ = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09", stats=stats, cost=cost)
    assert "surface_from" not in unpinned
