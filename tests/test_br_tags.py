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
    record = br_tags.tag_record("12501", history=True)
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
    # not the expiry): the historical record stays readable - but
    # only to a history read. The serving path (the modal route's
    # default) returns the no-call shape for a player who is not in
    # the current servable edition.
    monkeypatch.setattr(br_tags, "current_nfl_season", lambda: 2027)
    assert br_tags.get_live_tag("12501") is None
    assert br_tags.live_edition_stamp() is None
    assert br_tags.tag_record("12501") is None
    record = br_tags.tag_record("12501", history=True)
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
    # The serving path never falls back to an older edition, even
    # one whose season opened.
    assert br_tags.tag_record("77001") is None
    # A history read still gets the 2026 edition's expired record:
    # its season opened, so the fallback may read it.
    record = br_tags.tag_record("77001", history=True)
    assert record["verb"] == "Fade"
    assert record["state"] == "expired"
    # The 2027 edition's season has not opened: no record at all,
    # on either path (history opens the fallback walk, not the gate).
    assert br_tags.tag_record("12501") is None
    assert br_tags.tag_record("12501", history=True) is None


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


# ── Serving-path fallback scoping ────────────────────────────────────
# Preview opens the CURRENT edition's gate only. The historical
# fallback (older / superseded editions' records) is a graded/history
# read: the serving path never gets it, so a dropped player's old
# record cannot be resurrected into the modal (the Watson leak,
# 2026-12-29: r6's superseded succession Buy rendered as a live take).

def _r7_and_r6(store):
    """Current edition r7 (Golden only) + superseded r6 (Watson)."""
    r7 = _edition()
    r7["edition"] = "2027-preseason-r7"
    _write_current(store, r7)
    r6 = _edition(calls=[_watson_call()])
    r6["edition"] = "2027-preseason-r6"
    (store / "editions" / "2027-preseason-r6.json").write_text(
        json.dumps(r6))
    br_tags._cache.update(path=None, mtime=None, edition=None)


def test_preview_does_not_resurrect_superseded_record(store, monkeypatch):
    _r7_and_r6(store)
    _site_season(monkeypatch, 2026)  # gate closed: the leak conditions
    # Watson (8167) is not in the current edition. No serving read -
    # plain or preview - may fall back to his superseded r6 record.
    assert br_tags.tag_record("8167") is None
    assert br_tags.tag_record("8167", preview=True) is None
    # The history read is explicit and still works: with preview it
    # may open the old edition's gate inside the fallback and read
    # the record as what it is - expired, from r6.
    record = br_tags.tag_record("8167", preview=True, history=True)
    assert record["verb"] == "Buy"
    assert record["edition"] == "2027-preseason-r6"
    assert record["state"] == "expired"


def test_history_read_returns_the_graded_record(store, monkeypatch):
    _r7_and_r6(store)
    (store / "ledger.json").write_text(json.dumps({"entries": [{
        "player_id": "8167", "edition": "2027-preseason-r6",
        "grade": "hit", "grade_reason": "beat his price band",
    }]}))
    _site_season(monkeypatch, 2027)  # both editions' seasons opened
    # Serving path: Watson is not in the live edition - no record.
    assert br_tags.tag_record("8167") is None
    # History path (grading, recap reads): the graded r6 record.
    record = br_tags.tag_record("8167", history=True)
    assert record["edition"] == "2027-preseason-r6"
    assert record["state"] == "graded"
    assert record["outcome"] == "hit"
    # tag_for_season is the recap's frozen-call read: same record.
    by_season = br_tags.tag_for_season("8167", 2027)
    assert by_season["state"] == "graded"
    assert by_season["outcome"] == "hit"


def test_api_br_tag_admin_alone_does_not_preview(store, monkeypatch):
    """The Job 1 leak (2026-12-29): the operator's permanent
    admin session silently previewed gated editions, so tags
    rendered in his normal browsing while the public saw none.
    Preview now requires the explicit ?preview=1 ask on top of
    admin auth."""
    flask = pytest.importorskip("flask")
    from routes.br_tags_bp import br_tags_bp
    _write_current(store, _edition())
    _site_season(monkeypatch, 2026)  # gate closed
    app = flask.Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(br_tags_bp)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["is_admin"] = True
    # Bare admin session: the public view - no tag.
    assert client.get("/api/br-tag/12501").get_json() == {
        "tag": None, "edition": None}
    # Admin + explicit preview ask: the preview opens.
    body = client.get("/api/br-tag/12501?preview=1").get_json()
    assert body["tag"]["verb"] == "Buy"
    # The ask without admin: still closed.
    anon = app.test_client()
    assert anon.get("/api/br-tag/12501?preview=1").get_json() == {
        "tag": None, "edition": None}


def test_api_br_tag_preview_never_resurrects_superseded(store, monkeypatch):
    flask = pytest.importorskip("flask")
    from routes.br_tags_bp import br_tags_bp
    _r7_and_r6(store)
    _site_season(monkeypatch, 2026)  # gate closed
    app = flask.Flask(__name__)
    app.secret_key = "test"
    app.register_blueprint(br_tags_bp)
    client = app.test_client()
    with client.session_transaction() as sess:
        sess["is_admin"] = True
    # Even a fully explicit preview returns no tag for a player who
    # only exists in the superseded edition.
    body = client.get("/api/br-tag/8167?preview=1").get_json()
    assert body["tag"] is None
    # ...while the current edition's own player previews normally.
    body = client.get("/api/br-tag/12501?preview=1").get_json()
    assert body["tag"]["verb"] == "Buy"
    assert body["tag"]["edition"] == "2027-preseason-r7"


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
    stats, cost, proj = _injected_stats_and_cost(gen)
    edition, _notes = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09",
        stats=stats, cost=cost, proj=proj)
    pids = [c["player_id"] for c in edition["calls"]]
    assert len(pids) == len(set(pids))
    # The rush-led profiles cannot Fade via the receiving-led
    # leg; an heir priced inside the Upside band with a flash
    # window may also surface as an Upside Shot. Everything else
    # on the board is a Target. (Since the spine-overprice Fade
    # leg shipped, the back of the filler ladder can also Fade:
    # the fixture prices 20 fillers per position ahead of a
    # block of stars, so the spine genuinely disagrees with the
    # deepest fillers' prices by a half tier or more - those
    # Fades are the leg working, on the leg's own terms.)
    assert all(c["verb"] in ("Buy", "Upside Shot", "Fade")
               for c in edition["calls"])
    for c in edition["calls"]:
        if c["verb"] == "Fade":
            assert "spine_overprice" in c["legs"]
    buys = [c for c in edition["calls"] if c["verb"] == "Buy"]
    # Spine discipline: the real Tracker heirs carry the leg and
    # the gap, but the board is a call set - capped at the best
    # gaps, never the old 20+ list.
    assert 10 <= len(buys) <= gen.TARGET_MAX_CALLS
    for c in buys:
        assert "spine_gap" in c["legs"] and c["gap"] >= gen.TARGET_MIN_GAP


def _injected_stats_and_cost(gen):
    """Synthetic prior-season stats + redraft cost + spine
    projections under which the real Tracker heirs are Targets:
    the projection ranks them at the top of their position while
    the price sits a full band deeper (a clear gap), the Tracker
    supplies the situation leg, and the stat profiles are
    rush-led (so the receiving-led Fade leg cannot fire). 20
    cheap fillers per position sit ahead of the heirs in the
    cost ranks and at the bottom of the projection ranks."""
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
    agg, weekly, cost, proj = {}, {}, {}, {}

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
            # The fillers' projections descend gently with
            # their price (17.5 down the ladder, straddling the
            # heirs' 17.0): their expected ranks track their
            # price ranks (gap ~0), so the spine roughly agrees
            # with their prices and the spine-overprice Fade leg
            # - which fires on a half-tier disagreement at a
            # popular price - stays out of this fixture, as the
            # rush-led profiles already keep the receiving-led
            # leg out. The heirs keep a clear gap: priced 21+
            # at the position, projected in the top ~15.
            proj[pid] = {"proj_ppg": 17.5 - i * 0.05, "proj_gp": 17,
                         "adp": cost[pid], "pass_att": 0.0,
                         "rush_att": 0.0}
    for j, (pid, pos) in enumerate(sorted(heirs.items())):
        # Heir prices stay inside the top 6 rounds (ADP <= 72):
        # the Target band's ADP form, so every heir in the
        # fixture is Target-priced whatever his position's seam.
        cost[pid] = 55.0 + j * 0.5
        mk(pid, pos, 16.0, 98)
        proj[pid] = {"proj_ppg": 17.0, "proj_gp": 17,
                     "adp": cost[pid], "pass_att": 0.0,
                     "rush_att": 0.0}
    return (agg, weekly), cost, proj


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
    # Below the band: not an Upside Shot at any grade. The band
    # floor is the Target seam (band revision, 2026-12-29: the
    # Upside band starts where Targets end), so the no-fire
    # probe is a Target-priced cost rank - WR20 sits inside the
    # WR seam (32) even past pick 72.
    assert gen._upside_from_prospects(feats, weekly, {"p1": 85.0},
                                      _PROSPECTS, [],
                                      cost_rank={"p1": 20}) == []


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


def test_upside_from_prospects_elite_price_still_vetoes():
    import dashboard_services.br_tag_edition as gen
    feats = {"p1": _golden_feat()}
    weekly = {"p1": _burst_weekly()}
    top = {"p1": {"score": 88.0, "year": 2025, "pct": 0.97}}
    # Golden shape on the new path: elite prospect grade and a
    # real burst, but his redraft ADP rank already prices him
    # WR8 - no Upside Shot. Since the band revision the seam
    # stops him first (WR8 is Target-priced, inside the WR seam
    # of 32), before the elite veto is even reached; the veto
    # itself still guards the ranks between the seam and the
    # elite line where a position's seam is tighter (TE seam 7:
    # a TE10 is Upside-priced but elite-vetoed).
    notes = []
    assert gen._upside_from_prospects(
        feats, weekly, {"p1": 125.0}, top, notes,
        cost_rank={"p1": 8}) == []
    te_feats = {"p1": {"pos": "TE", "name": "Golden Shape",
                       "team": "GB", "age": 24.0, "gp": 16,
                       "opp": 60}}
    te_weekly = {"p1": {w: 12.0 for w in range(1, 18)}}
    notes = []
    assert gen._upside_from_prospects(
        te_feats, te_weekly, {"p1": 125.0}, top, notes,
        cost_rank={"p1": 10}) == []
    assert any("upside veto (priced elite" in n for n in notes)
    # Same shape at a genuinely late ADP rank passes.
    calls = gen._upside_from_prospects(
        feats, weekly, {"p1": 125.0}, top, [], cost_rank={"p1": 49})
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"


# ── Upside Shot elite-cost veto (Kaedon directive, 2026-12-28) ────
# The Upside Shot claim is cost-defined: a player already priced
# elite at his position has graduated out of the claim, whatever
# his opportunity path says. The veto reads THIS FORMAT'S price -
# the redraft ADP positional rank (format split, 2026-12-29) -
# never a dynasty trade-market or served-value rank. The Golden
# shape in redraft terms: overall ADP 125 but an elite ADP
# positional rank (WR8).


def test_upside_elite_cost_veto_threshold():
    import dashboard_services.br_tag_edition as gen
    notes = []
    assert gen.upside_elite_cost_veto("p1", 12, notes, "Edge", "WR")
    assert any("priced elite by ADP rank, WR12" in n for n in notes)
    # Rank 13 is outside the elite band: no veto.
    assert not gen.upside_elite_cost_veto("p1", 13, [], "Edge", "WR")
    # No price rank: he is not priced elite in this format, so
    # the veto cannot fire.
    assert not gen.upside_elite_cost_veto("p1", None, [], "Ghost", "WR")


def _golden_feat():
    return {"pos": "WR", "name": "Golden Shape", "team": "GB",
            "age": 24.0, "gp": 16}


def test_upside_from_stats_elite_price_vetoes_golden_shape():
    import dashboard_services.br_tag_edition as gen
    feats = {"p1": _golden_feat()}
    weekly = {"p1": {w: 19.7 for w in range(1, 18)}}
    # Qualifying on every other leg: late overall ADP, youth, a
    # starter-level 6-week window, and a tracked inheritance
    # path - but priced WR8 by ADP rank. Elite here, no Shot.
    # Since the band revision the seam stops him first (WR8 is
    # Target-priced); the elite veto still guards the ranks
    # between a tight seam and the elite line (TE seam 7).
    notes = []
    assert gen._upside_from_stats(
        feats, weekly, {"p1": 125.0}, {"p1"}, notes,
        cost_rank={"p1": 8}) == []
    te_feats = {"p1": {"pos": "TE", "name": "Golden Shape",
                       "team": "GB", "age": 24.0, "gp": 16}}
    te_weekly = {"p1": {w: 12.0 for w in range(1, 18)}}
    notes = []
    assert gen._upside_from_stats(
        te_feats, te_weekly, {"p1": 125.0}, set(), notes,
        cost_rank={"p1": 10}) == []
    assert any("upside veto (priced elite" in n for n in notes)
    # The same player shape at a genuinely late positional price
    # (WR49) still passes, and the stamp carries redraft prices
    # only - no dynasty fields ride on a redraft record.
    calls = gen._upside_from_stats(
        feats, weekly, {"p1": 125.0}, {"p1"}, [],
        cost_rank={"p1": 49})
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"
    assert calls[0]["cost"] == {"adp": 125.0, "cost_rank": 49}


def test_upside_from_traits_elite_price_vetoes(monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "_startup_adp", lambda notes: {"p1": 150.0})
    result = {"name": "Golden Shape", "position": "WR", "team": "GB",
              "age": 24, "ppg_cur_h": 15.0, "ppg_raw": 10.0,
              "prod_traits": [], "also_earned_traits": []}
    notes = []
    assert gen._upside_from_traits(
        {"p1": result}, notes, cost={"p1": 125.0},
        cost_rank={"p1": 8}) == []
    assert any("upside veto (priced elite" in n for n in notes)
    calls = gen._upside_from_traits(
        {"p1": result}, [], cost={"p1": 125.0}, cost_rank={"p1": 60})
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"


def _elite_upside_call(cost_rank):
    return {
        "player_id": "p1", "name": "Golden Shape", "position": "WR",
        "team": "GB", "verb": "Upside Shot", "confidence": "Speculative",
        "evidence": ["Costs almost nothing: redraft ADP 125"],
        "trigger": "path closes",
        "cost": {"adp": 125.0, "cost_rank": cost_rank},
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
    # The same call at a non-elite ADP rank survives assembly.
    monkeypatch.setattr(
        gen, "_upside_from_stats",
        lambda *a, **k: [_elite_upside_call(49)])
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
        _fade_call(), {"p1": {"adj_rank": 40}}, {}, {}, notes)
    assert any("no verifiable cost" in n for n in notes)


def test_fade_price_gate_blocks_when_price_agrees_with_outlook():
    import dashboard_services.br_tag_edition as gen
    # Cost RB14 (tier 2), TD-adjusted outlook RB17 (tier 2): the
    # market already prices the flaw. Nothing to fade.
    notes = []
    assert not gen.fade_price_gate(
        _fade_call(), {"p1": {"adj_rank": 17}},
        {"p1": 30.0}, {"p1": 14}, notes)
    assert any("full tier above" in n for n in notes)


def test_fade_price_gate_blocks_cheap_profile():
    import dashboard_services.br_tag_edition as gen
    # Adjusted outlook is deep, but so is the price (RB40): a flawed
    # profile that is already cheap is not a Fade.
    assert not gen.fade_price_gate(
        _fade_call(), {"p1": {"adj_rank": 60}},
        {"p1": 150.0}, {"p1": 40}, [])


def test_fade_price_gate_passes_and_stamps_adp_only():
    import dashboard_services.br_tag_edition as gen
    call = _fade_call()
    assert gen.fade_price_gate(
        call, {"p1": {"adj_rank": 30}}, {"p1": 30.0}, {"p1": 14}, [])
    # Redraft records carry redraft prices only (format split):
    # no dynasty value fields on the stamp, ever.
    assert call["cost"] == {"adp": 30.0, "cost_rank": 14}
    assert "full tier below" in call["price_note"]


def test_fade_price_gate_receiving_led_structural_form():
    import dashboard_services.br_tag_edition as gen
    # The Chase Brown form: receiving-led leg, cost tier 1, the
    # TD-adjusted outlook inside the cost tier. The backtest's
    # structural price form passes it; a tier-3 price would not.
    call = _fade_call(legs=("receiving_led_role",))
    assert gen.fade_price_gate(
        call, {"p1": {"adj_rank": 12}}, {"p1": 13.8}, {"p1": 8}, [])
    call2 = _fade_call(legs=("receiving_led_role",))
    assert not gen.fade_price_gate(
        call2, {"p1": {"adj_rank": 12}}, {"p1": 90.0}, {"p1": 30}, [])


def test_fade_price_gate_spine_form():
    import dashboard_services.br_tag_edition as gen
    # The spine form (iii): no TD-adjusted rank at all, but BR's
    # expected production rank sits a full tier below the price.
    call = _fade_call()
    spine = {"p1": {"expected_rank": 30, "price_rank": 8}}
    assert gen.fade_price_gate(
        call, {"p1": {}}, {"p1": 13.8}, {"p1": 8}, [], spine)
    assert call["expected_rank"] == 30 and call["price_rank"] == 8
    assert "full tier below" in call["price_note"]
    # Expected rank inside the price tier: the spine agrees with
    # the price, no Fade.
    call2 = _fade_call()
    spine2 = {"p1": {"expected_rank": 11, "price_rank": 8}}
    assert not gen.fade_price_gate(
        call2, {"p1": {}}, {"p1": 13.8}, {"p1": 8}, [], spine2)


def test_cost_stamp_and_evidence_line():
    import dashboard_services.br_tag_edition as gen
    stamp = gen.cost_stamp("p1", {"p1": 13.8}, {"p1": 8})
    assert stamp == {"adp": 13.8, "cost_rank": 8}
    call = {"position": "RB", "cost": stamp,
            "price_note": "a top-tier price on a receiving-led profile"}
    line = gen._cost_evidence_line(call)
    assert "Costs RB8 (ADP 14)" in line
    assert "trade-market" not in line
    assert "receiving-led" in line


def test_generate_edition_every_call_price_stamped(monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "trait_candidates", lambda notes: {})
    stats, cost, proj = _injected_stats_and_cost(gen)
    edition, _notes = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09",
        stats=stats, cost=cost, proj=proj)
    assert edition["costBasis"]["adp_season"] == 2026
    for call in edition["calls"]:
        stamp = call.get("cost") or {}
        assert stamp.get("adp") is not None or \
            stamp.get("startup_adp") is not None
        assert any("ADP" in str(e) for e in call["evidence"])


# ── Spine engine (Kaedon's clarified definition, 2026-12-29) ──────
# TARGET = outperform his ADP: BR's expected production rank
# (projected PPG) vs the ADP positional rank, spine first, with
# at least one situation leg explaining the gap. Any clear gap
# qualifies; beating last season is not required.

def _spine_row(expected, price, ppg=14.0, adp=80.0):
    return {"expected_rank": expected, "price_rank": price,
            "proj_ppg": ppg, "adp": adp, "gap": price - expected}


def _leg(name, strength=2):
    return {"leg": name, "strength": strength,
            "evidence": [f"{name} evidence"]}


def test_spine_ranks_gap_math():
    import dashboard_services.br_tag_edition as gen
    index = {"a": {"pos": "WR", "name": "A"}, "b": {"pos": "WR",
             "name": "B"}, "c": {"pos": "WR", "name": "C"}}
    proj = {"a": {"proj_ppg": 15.0, "proj_gp": 17, "adp": 90.0},
            "b": {"proj_ppg": 12.0, "proj_gp": 17, "adp": 20.0},
            "c": {"proj_ppg": 9.0, "proj_gp": 3, "adp": 150.0}}
    spine = gen.spine_ranks(proj, index, {"a": 90.0, "b": 20.0,
                                          "c": 150.0})
    # c's projection is a placeholder (gp < 8): no expected rank,
    # so no gap can be claimed for him.
    assert "c" not in spine
    assert spine["a"]["expected_rank"] == 1
    assert spine["a"]["price_rank"] == 2
    assert spine["a"]["gap"] == 1
    assert spine["b"]["gap"] == -1


def test_target_watson_shape_fires():
    import dashboard_services.br_tag_edition as gen
    # The injury-label discount: healthy rate intact (BR projects
    # WR9), the price faded on the missed time / label (WR27).
    index = {"wT": {"pos": "WR", "name": "Christian Watson",
                    "team": "GB"}}
    spine = {"wT": _spine_row(9, 27, ppg=14.5, adp=78.0)}
    legs = {"wT": [_leg("injury_discount")]}
    calls = gen._targets_from_spine(spine, legs, index,
                                    {"wT": 78.0}, {"wT": 27}, [])
    assert len(calls) == 1
    call = calls[0]
    assert call["verb"] == "Buy" and call["gap"] == 18
    assert "injury_discount" in call["legs"]
    assert "WR9" in call["evidence"][0] and "WR27" in call["evidence"][0]
    assert call["cost"] == {"adp": 78.0, "cost_rank": 27}


def test_target_hubbard_shape_fires():
    import dashboard_services.br_tag_edition as gen
    # The departure locks the role: the competition left, he is
    # the unquestioned lead, priced as a plain starter (RB14)
    # while the projection says RB4.
    index = {"hB": {"pos": "RB", "name": "Chuba Hubbard",
                    "team": "CAR"}}
    spine = {"hB": _spine_row(4, 14, ppg=16.5, adp=40.0)}
    legs = {"hB": [_leg("role_lock_departure", strength=3)]}
    calls = gen._targets_from_spine(spine, legs, index,
                                    {"hB": 40.0}, {"hB": 14}, [])
    assert len(calls) == 1
    assert "role_lock_departure" in calls[0]["legs"]
    # One leg, a 10-spot gap: Medium under the shipped rule (High
    # needs a 12+ gap or 4+ combined leg strength).
    assert calls[0]["confidence"] == "Medium"


def test_target_big_gap_without_leg_does_not_fire():
    import dashboard_services.br_tag_edition as gen
    # A raw projection gap with NO situation story does not ship:
    # that discipline is what keeps the board a call set.
    index = {"x1": {"pos": "WR", "name": "Mystery Gap", "team": "NYJ"}}
    spine = {"x1": _spine_row(5, 30, ppg=15.0, adp=110.0)}
    notes = []
    calls = gen._targets_from_spine(spine, {}, index,
                                    {"x1": 110.0}, {"x1": 30}, notes)
    assert calls == []
    assert any("no situation leg" in n for n in notes)


def test_target_obvious_elite_without_gap_does_not_fire():
    import dashboard_services.br_tag_edition as gen
    # Gibbs class: the projection and the price agree at the top.
    # No gap, no call - an obvious elite is not a Target.
    index = {"g1": {"pos": "RB", "name": "Elite Back", "team": "DET"}}
    spine = {"g1": _spine_row(2, 2, ppg=19.0, adp=3.0)}
    legs = {"g1": [_leg("team_context", strength=1)]}
    assert gen._targets_from_spine(spine, legs, index,
                                   {"g1": 3.0}, {"g1": 2}, []) == []
    # Even WITH a gap, an elite ADP rank is vetoed: no edge to
    # claim at the top of the board.
    spine2 = {"g1": _spine_row(1, 11, ppg=19.5, adp=12.0)}
    notes = []
    assert gen._targets_from_spine(spine2, legs, index,
                                   {"g1": 12.0}, {"g1": 11},
                                   notes) == []
    assert any("target veto (priced elite" in n for n in notes)


def test_upside_band_seam_and_ceiling_300():
    import dashboard_services.br_tag_edition as gen
    # Band revision (Kaedon, 2026-12-29): the Upside band starts
    # where Targets end - the seam, per position - superseding
    # the flat ADP-90 floor he set earlier the same day ("the
    # seam rules"). A player is Upside-priced only when he is
    # past the Target seam on BOTH forms (overall ADP > 72 AND
    # positional rank beyond the seam), inside the surface
    # ceiling, and no deeper than ADP 300.
    feats = {"p1": _rb_feat(ppg=9.0)}
    weekly = {"p1": {w: 15.0 for w in range(1, 18)}}
    # RB40 at ADP 95: past both seams (RB seam 26) - fires.
    assert len(gen._upside_from_stats(
        feats, weekly, {"p1": 95.0}, {"p1"}, [],
        cost_rank={"p1": 40})) == 1
    # RB20 at ADP 85: past pick 72, but inside the RB seam -
    # that is Target pricing, not an Upside Shot.
    assert gen._upside_from_stats(
        feats, weekly, {"p1": 85.0}, {"p1"}, [],
        cost_rank={"p1": 20}) == []
    # ADP inside the top 6 rounds is Target pricing at any rank.
    assert gen._upside_from_stats(
        feats, weekly, {"p1": 60.0}, {"p1"}, [],
        cost_rank={"p1": 40}) == []
    # Beyond the surface ceiling (RB60): never surfaced at all.
    assert gen._upside_from_stats(
        feats, weekly, {"p1": 150.0}, {"p1"}, [],
        cost_rank={"p1": 70}) == []
    # The deep tail stays noise: no call at ADP 350.
    assert gen._upside_from_stats(
        feats, weekly, {"p1": 350.0}, {"p1"}, [],
        cost_rank={"p1": 40}) == []


# ── Band revision (Kaedon rulings, 2026-12-29) ─────────────────────
# Verbs split by price band: Targets are the refined top-6-round
# calls (overall ADP <= 72, or the position's seam rank), Upside
# Shots start past the seam, and nothing surfaces beyond the
# startable + bench ceiling at a position. The Fade gains the
# spine-overprice and rookie legs.

def test_target_small_gap_watson_2026_shape_surfaces():
    import dashboard_services.br_tag_edition as gen
    # The real 2026 shape: gap of only 3, but in band (ADP 66,
    # inside the top 6 rounds) with a strong leg. On the v1
    # board this call was buried under deep triple-digit-gap
    # mirages; with the band in place it surfaces.
    index = {"wT": {"pos": "WR", "name": "Christian Watson",
                    "team": "GB"}}
    spine = {"wT": _spine_row(26, 29, ppg=13.0, adp=66.0)}
    legs = {"wT": [_leg("injury_discount"),
                   _leg("inheritance_incumbent", strength=1)]}
    calls = gen._targets_from_spine(spine, legs, index,
                                    {"wT": 66.0}, {"wT": 29}, [])
    assert len(calls) == 1 and calls[0]["name"] == "Christian Watson"
    assert calls[0]["gap"] == 3


def test_target_seam_form_admits_late_position_curve():
    import dashboard_services.br_tag_edition as gen
    # Past pick 72 on overall ADP, but inside the position's
    # seam (RB26): the RB draft curve puts RB26 at the 6-round
    # line, so this is Target pricing for an RB.
    index = {"s1": {"pos": "RB", "name": "Seam Back", "team": "T"}}
    spine = {"s1": _spine_row(18, 26, ppg=13.5, adp=85.0)}
    legs = {"s1": [_leg("inheritance_step_up")]}
    calls = gen._targets_from_spine(spine, legs, index,
                                    {"s1": 85.0}, {"s1": 26}, [])
    assert len(calls) == 1
    # One rank deeper (RB27 at the same ADP): past the seam on
    # both forms - not a Target.
    spine2 = {"s1": _spine_row(18, 27, ppg=13.5, adp=85.0)}
    notes = []
    assert gen._targets_from_spine(spine2, legs, index,
                                   {"s1": 85.0}, {"s1": 27},
                                   notes) == []
    assert any("past the Target band" in n for n in notes)


def test_target_purdy_shape_is_outside_the_band():
    import dashboard_services.br_tag_edition as gen
    # The 2026 file's actual numbers: Purdy priced QB15 at
    # overall ADP 122. The QB seam read off the draft curve is
    # 8 (QB8's ADP is ~78 in that file) - a QB15 is a round-11
    # pick in 1QB, and the top-6-rounds band says so, however
    # good the call was. He is not a Target under the band.
    index = {"pQ": {"pos": "QB", "name": "Brock Purdy",
                    "team": "SF"}}
    spine = {"pQ": _spine_row(9, 15, ppg=21.0, adp=122.0)}
    legs = {"pQ": [_leg("injury_discount")]}
    notes = []
    assert gen._targets_from_spine(spine, legs, index,
                                   {"pQ": 122.0}, {"pQ": 15},
                                   notes) == []
    assert any("past the Target band" in n for n in notes)


def test_projection_mirage_surfaces_as_nothing():
    import dashboard_services.br_tag_edition as gen
    # The 2024/25 board tops: priced WR200, "projected" WR90 -
    # a triple-digit gap that graded free. Beyond the surface
    # ceiling (WR96) he is not a Target, and the same price
    # rank keeps him out of the Upside providers too: no verb,
    # anywhere.
    index = {"m1": {"pos": "WR", "name": "Mirage Wideout",
                    "team": "T"}}
    spine = {"m1": _spine_row(90, 200, ppg=10.0, adp=280.0)}
    legs = {"m1": [_leg("team_context", strength=1)]}
    notes = []
    assert gen._targets_from_spine(spine, legs, index,
                                   {"m1": 280.0}, {"m1": 200},
                                   notes) == []
    assert any("beyond the startable" in n for n in notes)
    feats = {"m1": {"pos": "WR", "name": "Mirage Wideout",
                    "team": "T", "age": 23.0, "gp": 12}}
    weekly = {"m1": {w: 16.0 for w in range(1, 18)}}
    assert gen._upside_from_stats(feats, weekly, {"m1": 280.0},
                                  set(), [],
                                  cost_rank={"m1": 200}) == []
    prospects = {"m1": {"score": 90.0, "year": 2025, "pct": 0.97}}
    assert gen._upside_from_prospects(feats, weekly, {"m1": 280.0},
                                      prospects, [],
                                      cost_rank={"m1": 200}) == []


def test_golden_shape_classifies_upside_not_target():
    import dashboard_services.br_tag_edition as gen
    # Golden 2026: priced WR49 at ADP 126 with a step-up leg -
    # a real call, but past the Target seam on both forms, so
    # the verb is Upside Shot (his prior-season flash carries
    # the film path), never Target.
    index = {"g1": {"pos": "WR", "name": "Matthew Golden",
                    "team": "GB"}}
    spine = {"g1": _spine_row(43, 49, ppg=12.5, adp=126.0)}
    legs = {"g1": [_leg("inheritance_step_up")]}
    assert gen._targets_from_spine(spine, legs, index,
                                   {"g1": 126.0}, {"g1": 49},
                                   []) == []
    feats = {"g1": {"pos": "WR", "name": "Matthew Golden",
                    "team": "GB", "age": 23.0, "gp": 12}}
    weekly = {"g1": {w: 15.0 for w in range(1, 18)}}
    calls = gen._upside_from_stats(feats, weekly, {"g1": 126.0},
                                   set(), [], cost_rank={"g1": 49})
    assert len(calls) == 1 and calls[0]["verb"] == "Upside Shot"


def test_spine_overprice_fade_fires_on_brown_shape():
    import dashboard_services.br_tag_edition as gen
    # A.J. Brown 2026: priced WR7, BR projects WR46. No
    # production leg describes a WR like this - the overprice
    # itself is the claim (Kaedon's second Fade basis), and the
    # half-tier spine line is what the backtest supports.
    index = {"b1": {"pos": "WR", "name": "Priced Star",
                    "team": "T"}}
    spine = {"b1": _spine_row(46, 7, ppg=13.0, adp=14.0)}
    calls = gen._fade_from_spine(spine, {}, index, {"b1": 14.0},
                                 {"b1": 7}, [])
    assert len(calls) == 1 and calls[0]["verb"] == "Fade"
    assert "spine_overprice" in calls[0]["legs"]
    assert calls[0]["confidence"] == "High"
    assert calls[0]["cost"] == {"adp": 14.0, "cost_rank": 7}
    # A 3-spot disagreement at a popular price is inside the
    # noise: the -5..-1 tranche graded at baseline.
    spine2 = {"b1": _spine_row(10, 7, ppg=16.0, adp=14.0)}
    assert gen._fade_from_spine(spine2, {}, index, {"b1": 14.0},
                                {"b1": 7}, []) == []
    # Not popular: the same disagreement at WR40 is not a Fade.
    spine3 = {"b1": _spine_row(52, 40, ppg=11.0, adp=120.0)}
    assert gen._fade_from_spine(spine3, {}, index, {"b1": 120.0},
                                {"b1": 40}, []) == []


def test_rookie_fade_fires_and_veteran_lookalike_does_not():
    import dashboard_services.br_tag_edition as gen
    # Priced RB10 with no NFL production on record and the
    # projection below the price: the market is charging a
    # starter price for an empty track record.
    index = {"r1": {"pos": "RB", "name": "Incoming Back",
                    "team": "T", "draft_year": 2027}}
    spine = {"r1": _spine_row(14, 10, ppg=13.0, adp=30.0)}
    calls = gen._fade_from_rookies(spine, {}, {}, index,
                                   {"r1": 30.0}, {"r1": 10}, 2027,
                                   [])
    assert len(calls) == 1 and calls[0]["verb"] == "Fade"
    assert "rookie_no_production" in calls[0]["legs"]
    # The projection endorses him (gap > 0): no Fade - a priced
    # rookie BR likes is a different claim, not this leg.
    spine2 = {"r1": _spine_row(6, 10, ppg=15.0, adp=30.0)}
    assert gen._fade_from_rookies(spine2, {}, {}, index,
                                  {"r1": 30.0}, {"r1": 10}, 2027,
                                  []) == []
    # A veteran returning from a lost season also has no
    # prior-season rows, but his draft_year gives him away:
    # this leg is about an empty track record at a career's
    # start, not about missed time.
    index2 = {"r1": {"pos": "RB", "name": "Returning Vet",
                     "team": "T", "draft_year": 2021}}
    assert gen._fade_from_rookies(spine, {}, {}, index2,
                                  {"r1": 30.0}, {"r1": 10}, 2027,
                                  []) == []
    # Any prior-season production at all: not this leg.
    assert gen._fade_from_rookies(
        spine, {"r1": {"gp": 9}}, {}, index, {"r1": 30.0},
        {"r1": 10}, 2027, []) == []


def test_hampton_and_rice_shapes_draw_no_fade():
    import dashboard_services.br_tag_edition as gen
    # Hampton 2026: priced RB9, projected RB12 (gap -3) off a
    # real 9-game prior sample. Not a rookie (production
    # exists), and -3 is inside the spine noise: no Fade leg
    # fires. His collapse was real and the preseason data did
    # not separate it - the engine's honest miss, pinned here
    # so nobody name-patches him in later.
    index = {"h1": {"pos": "RB", "name": "Omarion Hampton",
                    "team": "LAC", "draft_year": 2025}}
    spine = {"h1": _spine_row(12, 9, ppg=15.0, adp=16.0)}
    feats = {"h1": {"pos": "RB", "name": "Omarion Hampton",
                    "team": "LAC", "gp": 9, "ppg": 15.1}}
    health = {"h1": {"gp": 9, "ppg": 15.1, "opp": 150.0,
                     "missed": 8}}
    assert gen._fade_from_spine(spine, feats, index,
                                {"h1": 16.0}, {"h1": 9}, []) == []
    assert gen._fade_from_rookies(spine, feats, health, index,
                                  {"h1": 16.0}, {"h1": 9}, 2026,
                                  []) == []
    # Rice 2026: priced WR12, projected WR12 - the spine AGREED
    # with the price (gap 0). No leg fires on agreement. (His
    # suspension was 2025, not 2026; the corrected trace is in
    # the spec.)
    index2 = {"r2": {"pos": "WR", "name": "Rashee Rice",
                     "team": "KC", "draft_year": 2023}}
    spine2 = {"r2": _spine_row(12, 12, ppg=17.0, adp=30.0)}
    feats2 = {"r2": {"pos": "WR", "name": "Rashee Rice",
                     "team": "KC", "gp": 8, "ppg": 18.8}}
    health2 = {"r2": {"gp": 8, "ppg": 18.8, "opp": 60.0,
                      "missed": 9}}
    assert gen._fade_from_spine(spine2, feats2, index2,
                                {"r2": 30.0}, {"r2": 12}, []) == []
    assert gen._fade_from_rookies(spine2, feats2, health2, index2,
                                  {"r2": 30.0}, {"r2": 12}, 2026,
                                  []) == []


def test_target_floor_reserve_smaller_clear_gaps():
    import dashboard_services.br_tag_edition as gen
    # Volume floor (Kaedon correction, 2026-12-29): "at least
    # 5" is a floor, not a target size. When strict supply
    # (gap >= 3) is thin, smaller clear gaps with a real leg
    # are held as marked reserves - never above the floor,
    # and a gap-0 or no-leg name is never fabricated in.
    index = {pid: {"pos": "WR", "name": pid, "team": "T"}
             for pid in ("s1", "f2", "f1", "z0", "nl")}
    spine = {
        "s1": _spine_row(20, 28, ppg=13.0, adp=60.0),   # gap 8
        "f2": _spine_row(24, 26, ppg=12.5, adp=62.0),   # gap 2
        "f1": _spine_row(25, 26, ppg=12.4, adp=63.0),   # gap 1
        "z0": _spine_row(26, 26, ppg=12.3, adp=64.0),   # gap 0
        "nl": _spine_row(10, 29, ppg=14.0, adp=65.0),   # no leg
    }
    legs = {pid: [_leg("team_context", strength=1)]
            for pid in ("s1", "f2", "f1", "z0")}
    calls = gen._targets_from_spine(
        spine, legs, index,
        {pid: s["adp"] for pid, s in spine.items()},
        {pid: s["price_rank"] for pid, s in spine.items()}, [])
    by_name = {c["name"]: c for c in calls}
    assert set(by_name) == {"s1", "f2", "f1"}
    assert by_name["s1"]["_floor_fill"] is False
    assert by_name["f2"]["_floor_fill"] is True
    assert by_name["f1"]["_floor_fill"] is True
    assert by_name["f2"]["confidence"] == "Medium"


def test_fade_floor_tiers_widen_inside_the_same_legs():
    import dashboard_services.br_tag_edition as gen
    # Spine floor tier: a -3 gap is inside the strict noise
    # line, but the -1..-5 tranche still beats the baseline -
    # it fires only as a marked floor call.
    index = {"b1": {"pos": "WR", "name": "Priced Star",
                    "team": "T"}}
    spine = {"b1": _spine_row(10, 7, ppg=16.0, adp=14.0)}
    assert gen._fade_from_spine(spine, {}, index, {"b1": 14.0},
                                {"b1": 7}, []) == []
    calls = gen._fade_from_spine(
        spine, {}, index, {"b1": 14.0}, {"b1": 7}, [],
        min_gap=gen.FADE_FLOOR_MIN_GAP, floor_fill=True)
    assert len(calls) == 1 and calls[0]["_floor_fill"] is True
    # Rookie floor tier: the same no-track-record shape with
    # the projection a spot above the price (the study's
    # gap <= +2 tranche).
    index2 = {"r1": {"pos": "RB", "name": "Incoming Back",
                     "team": "T", "draft_year": 2027}}
    spine2 = {"r1": _spine_row(8, 10, ppg=14.0, adp=30.0)}
    assert gen._fade_from_rookies(spine2, {}, {}, index2,
                                  {"r1": 30.0}, {"r1": 10}, 2027,
                                  []) == []
    calls2 = gen._fade_from_rookies(
        spine2, {}, {}, index2, {"r1": 30.0}, {"r1": 10}, 2027,
        [], max_gap=2, floor_fill=True)
    assert len(calls2) == 1 and calls2[0]["_floor_fill"] is True
    # Quality order: the rookie leg outranks the spine leg.
    assert gen._quality_key(calls2[0], spine2) \
        < gen._quality_key(calls[0], spine)


def test_upside_floor_tier_is_flash3_without_a_grade():
    import dashboard_services.br_tag_edition as gen
    # A 3-week burst on a 4-game sample: no 6-week film path
    # (gp < 6) and no prospect grade - the floor tier only.
    feats = {"p1": {"pos": "WR", "name": "Burst Wideout",
                    "team": "T", "age": 23.0, "gp": 4}}
    weekly = {"p1": {1: 16.0, 2: 15.0, 3: 17.0, 4: 2.0}}
    assert gen._upside_from_stats(feats, weekly, {"p1": 150.0},
                                  set(), [],
                                  cost_rank={"p1": 40}) == []
    calls = gen._upside_from_flash3(feats, weekly, {"p1": 150.0},
                                    [], cost_rank={"p1": 40})
    assert len(calls) == 1 and calls[0]["_floor_fill"] is True
    assert "flash_window_3wk_floor" in calls[0]["legs"]


def test_generate_edition_floor_spends_reserves_only_to_five(
        monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "trait_candidates", lambda notes: {})
    for fn in ("_fade_from_traits", "_fade_from_stats",
               "_fade_from_spine", "_fade_from_rookies",
               "_upside_from_traits", "_upside_from_stats",
               "_upside_from_prospects", "_upside_from_flash3"):
        monkeypatch.setattr(gen, fn, lambda *a, **k: [])
    monkeypatch.setattr(gen, "prospect_grades", lambda notes: {})

    def buy(pid, gap, strength, floor):
        return {"player_id": pid, "name": pid, "position": "WR",
                "team": "T", "verb": "Buy", "confidence": "Medium",
                "evidence": [f"Costs WR20 (ADP 50): gap {gap}"],
                "trigger": "x", "legs": ["spine_gap"],
                "cost": {"adp": 50.0, "cost_rank": 20},
                "gap": gap, "_rank_strength": strength,
                "_floor_fill": floor}

    pool = [buy("s9", 9, 1, False), buy("s8", 8, 1, False),
            buy("s7", 7, 1, False), buy("f2a", 2, 3, True),
            buy("f2b", 2, 2, True), buy("f2c", 2, 1, True)]
    monkeypatch.setattr(gen, "_targets_from_spine",
                        lambda *a, **k: pool)
    edition, notes = gen.generate_edition(
        2027, "2026-12-29", "2027-09-09", stats=({}, {}), cost={})
    buys = [c for c in edition["calls"] if c["verb"] == "Buy"]
    # Three strict + the two best reserves = the floor of
    # five; the third reserve is not spent, and no internal
    # floor/rank fields leak into the frozen edition.
    assert [c["name"] for c in buys] == ["s9", "s8", "s7",
                                         "f2a", "f2b"]
    assert not any(k.startswith("_") for c in buys for k in c)
    assert any("Buy floor: 2 floor-tier" in n for n in notes)
    # The other verbs ship short rather than padded, and the
    # shortfall is named with its supply numbers.
    assert any("Fade shortfall: only 0 honest calls" in n
               for n in notes)
    assert any("Upside Shot shortfall: only 0 honest calls" in n
               for n in notes)


def test_generate_edition_assembly_drops_beyond_ceiling_buy(
        monkeypatch):
    import dashboard_services.br_tag_edition as gen
    monkeypatch.setattr(gen, "trait_candidates", lambda notes: {})
    deep_buy = {
        "player_id": "p1", "name": "Mirage Wideout",
        "position": "WR", "team": "T", "verb": "Buy",
        "confidence": "Medium", "evidence": ["ADP 280"],
        "trigger": "x", "cost": {"adp": 280.0, "cost_rank": 150},
        "legs": ["spine_gap", "team_context"],
    }
    monkeypatch.setattr(gen, "_targets_from_spine",
                        lambda *a, **k: [deep_buy])
    edition, notes = gen.generate_edition(
        2027, "2026-12-29", "2027-09-09", stats=({}, {}), cost={})
    assert [c for c in edition["calls"] if c["verb"] == "Buy"] == []
    assert any("surfacing ceiling at assembly" in n for n in notes)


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
    stats, cost, proj = _injected_stats_and_cost(gen)
    pinned, _ = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09", stats=stats, cost=cost,
        proj=proj, surface_from="2027-07-01")
    assert pinned["surface_from"] == "2027-07-01"
    # The pin governs the gate even when the site season has rolled.
    assert br_tags.edition_surface_open(
        pinned, today=date(2027, 6, 30)) is False
    assert br_tags.edition_surface_open(
        pinned, today=date(2027, 7, 1)) is True
    unpinned, _ = gen.generate_edition(
        2027, "2026-12-28", "2027-09-09", stats=stats, cost=cost,
        proj=proj)
    assert "surface_from" not in unpinned


# ── ADP drift revalidation ─────────────────────────────────────
# An edition freezes price at generation; revalidation reprices
# the served calls against the newest ADP snapshot and drops (in
# a new serving revision, never by editing the frozen snapshot)
# any call whose price premise died. State is a function of the
# current price: drift back and the call restores.

def _spine_target(**over):
    call = {
        "player_id": "8167", "name": "Christian Watson",
        "position": "WR", "team": "GB", "verb": "Buy",
        "confidence": "High",
        "evidence": ["BR projects WR26 (14.1 PPG) against a WR31 "
                     "price (ADP 66): a 5-spot gap"],
        "trigger": "Changes if his ADP rises to meet the "
                   "projection",
        "legs": ["spine_gap", "injury_discount"],
        "cost": {"adp": 66.0, "cost_rank": 31},
        "gap": 5, "expected_rank": 26, "price_rank": 31,
    }
    call.update(over)
    return call


def _spine_edition(calls, edition="2027-preseason-r7"):
    return {"edition": edition, "season": 2027,
            "asOf": "2026-12-29", "expiry": "2027-09-09",
            "costBasis": {"adp_season": 2026,
                          "adp_source": "gen_snapshot.json"},
            "calls": calls}


def _cost_at_rank(pid, pos, rank, adp=None):
    """A cost map + players index where ``pid`` lands exactly at
    positional price rank ``rank`` (fillers fill the other slots)."""
    cost, index = {}, {}
    for i in range(1, 41):
        fid = f"f{i}"
        cost[fid] = 40.0 + i
        index[fid] = {"pos": pos, "name": f"Filler {i}",
                      "team": "FA"}
    cost[pid] = (40.0 + rank - 0.5) if adp is None else adp
    index[pid] = {"pos": pos, "name": "Test Player", "team": "GB"}
    return cost, index


def test_drift_target_gap_closed_drops_and_drift_back_restores(store,
                                                              monkeypatch):
    import dashboard_services.br_tag_edition as gen
    _site_season(monkeypatch, 2027)
    base = _spine_edition([_spine_target()])
    _write_current(store, base)
    base_snapshot = (store / "editions"
                     / "2027-preseason-r7.json").read_bytes()
    assert br_tags.get_live_tag("8167")["verb"] == "Buy"
    # His ADP improves: WR31 -> WR27, so the gap closes 5 -> 1,
    # under the strict Target floor of 3. He stops serving.
    cost, index = _cost_at_rank("8167", "WR", 27)
    revised, events, _notes = gen.revalidate_edition(
        base, cost=cost, cost_source="newer_snapshot.json",
        as_of="2027-02-01", index=index)
    assert revised is not None
    assert revised["edition"] == "2027-preseason-r8"
    assert [(e["action"], e["old_gap"], e["new_gap"])
            for e in events] == [("dropped", 5, 1)]
    gen.write_revalidation(revised, events)
    br_tags._cache.update(path=None, mtime=None, edition=None)
    assert br_tags.get_live_tag("8167") is None
    assert "8167" not in br_tags.live_tag_map()
    # The frozen base snapshot is byte-identical; the ledger
    # carries the drift event with the snapshot stamp.
    assert (store / "editions"
            / "2027-preseason-r7.json").read_bytes() == base_snapshot
    ledger = br_tags.load_ledger()
    drift_entries = [e for e in ledger["entries"]
                     if e.get("kind") == "drift"]
    assert len(drift_entries) == 1
    assert drift_entries[0]["action"] == "dropped"
    assert drift_entries[0]["adp_source"] == "newer_snapshot.json"
    assert drift_entries[0]["base_edition"] == "2027-preseason-r7"
    # ADP drifts back to WR31: the gap reopens and he serves
    # again - the drop was never a one-way deletion.
    current = br_tags.load_current_edition()
    cost, index = _cost_at_rank("8167", "WR", 31)
    revised2, events2, _ = gen.revalidate_edition(
        current, cost=cost, cost_source="newest_snapshot.json",
        as_of="2027-02-08", index=index)
    assert revised2["edition"] == "2027-preseason-r9"
    assert [(e["action"], e["old_gap"], e["new_gap"])
            for e in events2] == [("restored", 1, 5)]
    gen.write_revalidation(revised2, events2)
    br_tags._cache.update(path=None, mtime=None, edition=None)
    assert br_tags.get_live_tag("8167")["verb"] == "Buy"


def test_drift_stable_gap_leaves_edition_untouched(store):
    import dashboard_services.br_tag_edition as gen
    base = _spine_edition([_spine_target()])
    _write_current(store, base)
    # Same price as frozen (WR31, ADP 66.0): nothing to revise.
    cost, index = {}, {}
    for i in range(30):
        fid = f"lo{i}"
        cost[fid] = 30.0 + i
        index[fid] = {"pos": "WR", "name": f"Lo {i}", "team": "FA"}
    for i in range(9):
        fid = f"hi{i}"
        cost[fid] = 100.0 + i
        index[fid] = {"pos": "WR", "name": f"Hi {i}", "team": "FA"}
    cost["8167"] = 66.0
    index["8167"] = {"pos": "WR", "name": "Christian Watson",
                     "team": "GB"}
    revised, events, _notes = gen.revalidate_edition(
        base, cost=cost, cost_source="same_snapshot.json",
        as_of="2027-02-01", index=index)
    assert revised is None and events == []
    assert not (store / "editions"
                / "2027-preseason-r8.json").exists()
    assert br_tags.load_ledger()["entries"] == []


def test_drift_fade_whose_gap_closed_is_dropped():
    import dashboard_services.br_tag_edition as gen
    fade = {
        "player_id": "9001", "name": "Overpriced Wideout",
        "position": "WR", "team": "FA", "verb": "Fade",
        "confidence": "Medium",
        "evidence": ["BR projects WR28 against a WR20 price"],
        "trigger": "Changes if his ADP falls to the projection",
        "legs": ["spine_overprice"],
        "cost": {"adp": 30.0, "cost_rank": 20},
        "gap": -8, "expected_rank": 28, "price_rank": 20,
    }
    base = _spine_edition([fade])
    # Price falls WR20 -> WR24: gap -8 -> -4, inside the strict
    # spine-overprice line of -6 (and still inside the popular
    # cap, so the gap is the reason he drops).
    cost, index = _cost_at_rank("9001", "WR", 24)
    revised, events, _notes = gen.revalidate_edition(
        base, cost=cost, cost_source="newer_snapshot.json",
        as_of="2027-02-01", index=index)
    assert revised is not None
    assert [(e["action"], e["old_gap"], e["new_gap"])
            for e in events] == [("dropped", -8, -4)]
    assert revised["calls"][0]["drift"]["state"] == "dropped"


def test_drift_upside_riser_leaves_board_without_promotion():
    import dashboard_services.br_tag_edition as gen
    upside = {
        "player_id": "7001", "name": "Deep Sleeper",
        "position": "WR", "team": "FA", "verb": "Upside Shot",
        "confidence": "Speculative",
        "evidence": ["starter-level flash at a deep price"],
        "trigger": "Changes if his price runs",
        "legs": ["flash_window"],
        "cost": {"adp": 150.0, "cost_rank": 40},
    }
    base = _spine_edition([upside])
    # His price runs to WR20 / ADP ~60: Target-band pricing.
    # The Upside claim dies; he is NOT auto-promoted to a Buy.
    cost, index = _cost_at_rank("7001", "WR", 20, adp=60.0)
    revised, events, notes = gen.revalidate_edition(
        base, cost=cost, cost_source="newer_snapshot.json",
        as_of="2027-02-01", index=index)
    assert [e["action"] for e in events] == ["dropped"]
    call = revised["calls"][0]
    assert call["verb"] == "Upside Shot"
    assert call["drift"]["state"] == "dropped"
    assert not any(c["verb"] == "Buy" for c in revised["calls"])
    assert any("NOT auto-promoted" in n for n in notes)

