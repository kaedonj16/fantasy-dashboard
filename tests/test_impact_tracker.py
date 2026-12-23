"""Offseason Impact Tracker: engine parity, contract table, stored
calls schema, and offseason-mode gating.

The engine tests pin the ported verdict logic to the calls the
validated backtest system produced in its frozen label check (v2), so
a future port or data change cannot silently drift the grades.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

ASOF = 2026
ALLOWED_LABELS = {"Stock Up", "Stock Down", "Balanced", "No Call"}


# ---------------------------------------------------------------- engine

def _system():
    from dashboard_services.impact_tracker.engine import System
    return System()


def test_engine_parity_movers():
    s = _system()
    # Frozen v2 label-check calls (label_check_system_calls_v2.json).
    assert s.judge_mover("00-0034827", "BUF", asof=ASOF)["label"] == "Stock Up"      # Moore: BUF WR1 (peak-share insertion; Kaedon ruling 2026-12-22)
    assert s.judge_mover("00-0035676", "NE", asof=ASOF)["label"] == "Balanced"      # Brown
    assert s.judge_mover("00-0038134", "KC", asof=ASOF)["label"] == "Balanced"      # Walker
    assert s.judge_mover("00-0035228", "MIN", asof=ASOF)["label"] == "Stock Down"   # Kyler
    assert s.judge_mover("00-0037816", "NE", asof=ASOF)["label"] == "Stock Up"      # Doubs


def test_engine_parity_rookie_origination():
    s = _system()
    # Love's Down is the narrow extreme-environment Situation origination.
    love = s.judge_rookie("Jeremiyah Love", "RB", "ARI", 1, asof=ASOF)
    assert love["label"] == "Stock Down"
    assert love["legs"]["situation_originated"] is True
    lemon = s.judge_rookie("Makai Lemon", "WR", "PHI", 1, asof=ASOF)
    assert lemon["label"] == "Stock Up"


def test_engine_parity_departure_and_qb_change():
    s = _system()
    heirs = s.judge_departure("00-0035676", asof=ASOF)  # A.J. Brown leaves PHI
    by_name = {r["subject"]: r["label"] for r in heirs}
    assert by_name.get("DeVonta Smith") == "Stock Up"
    res = s.judge_qb_change(team="MIA", out_gsis="00-0036212",
                            in_gsis="00-0038128", asof=ASOF)
    assert res["displaced_qb"]["label"] == "Stock Down"
    assert res["lead_rb_receiving"]["label"] == "Stock Down"  # Achane


def test_engine_no_call_for_missing_prior_row():
    s = _system()
    with pytest.raises(Exception):
        s.judge_mover("00-0036139", "PIT", asof=ASOF)  # Dowdle: no prior-season row


# -------------------------------------------------------------- contracts

def test_contract_labels_from_reported_table():
    from dashboard_services.impact_tracker import contracts
    deals = contracts.load_contracts()
    by_name = {d["player"]: d for d in deals}
    assert contracts.pay_label(by_name["Kenneth Walker III"]) == "#4 highest-paid RB"
    assert contracts.pay_label(by_name["Travis Etienne Jr."]) == "#6 highest-paid RB"
    assert contracts.pay_label(by_name["Isaiah Likely"]) == "#5 highest-paid TE"
    # A minimum-salary deal in a thin table gets terms, not a rank label.
    assert contracts.pay_label(by_name["Kyler Murray"]) is None
    ctx = contracts.contract_context("Kenneth Walker")  # engine display name
    assert ctx is not None and ctx["label"] == "#4 highest-paid RB"


def test_contract_guarantee_governs_on_conflict():
    from dashboard_services.impact_tracker import contracts
    deals = []
    for i in range(20):
        deals.append({"player": f"Peer {i}", "pos": "RB", "team": "BUF",
                      "apy_m": 30.0 - i, "guaranteed_m": 5.0})
    target = {"player": "Target", "pos": "RB", "team": "BUF",
              "apy_m": 9.0, "guaranteed_m": 50.0}
    deals.append(target)
    apy_rank, gua_rank, governing, metric = contracts.pay_ranks(target, deals)
    assert apy_rank == 21 and gua_rank == 1
    assert metric == "guarantee" and governing == 1
    assert contracts.pay_label(target, deals) == "#1 highest-paid RB"


# ------------------------------------------------------------ stored calls

def test_stored_calls_schema():
    from dashboard_services.impact_tracker import feed
    data = feed.load_feed()
    assert data is not None and data["events"], "stored calls must be built"
    assert data["asof_season"] == 2026 and data["data_through_season"] == 2025
    n = 0
    for ev in data["events"]:
        assert ev["subjects"], f"event {ev['id']} renders no subjects"
        for sub in ev["subjects"]:
            n += 1
            assert sub["label"] in ALLOWED_LABELS
            assert "Major" not in sub["label"], "no validated sizing mechanism ships"
            assert sub["evidence"], "every call carries its evidence trail"
            assert sub["trigger"], "every call carries a what-changes-this trigger"
            assert not any("delta" in k for k in sub), "directional only, no numeric deltas"
    assert n >= 100


# ---------------------------------------------------------------- gating

def test_page_and_api_serve_in_offseason(offline_client):
    r = offline_client.get("/sleeper/2026/123456789/impact-tracker")
    assert r.status_code == 200
    body = r.get_data(as_text=True)
    assert "Offseason Impact Tracker" in body
    assert "Kenneth Walker" in body
    assert "Depth Receiver signs" not in body  # mock data is preview-only, never public
    api = offline_client.get("/api/impact-tracker")
    assert api.status_code == 200
    payload = api.get_json()
    assert payload["ok"] is True and len(payload["events"]) >= 30


def test_page_and_api_hidden_in_season(offline_client, monkeypatch):
    import app
    monkeypatch.setattr(app, "get_nfl_state", lambda: {
        "season": "2026", "season_type": "regular", "week": 3, "display_week": 3})
    r = offline_client.get("/sleeper/2026/123456789/impact-tracker",
                           follow_redirects=False)
    assert r.status_code in (301, 302)
    api = offline_client.get("/api/impact-tracker")
    assert api.status_code == 404


def test_preview_cards_render_mock_panels():
    from dashboard_services.pages.impact_tracker_page import (
        build_impact_tracker_body)
    body = build_impact_tracker_body(2026, preview=True)
    # The mock's full card treatment renders from the preview data:
    # per-card At a Glance, the run map with gap tiles, structured Why
    # breakdowns, profile lines, and the Superseded banner.
    for probe in ("At a Glance", "RB environment index", "19.4, bottom tier",
                  "Run Map · Love carry direction", "48.4", "Middle is the read",
                  "Rising Core · Age 21", "Core Piece · Age 26",
                  "Working for him", "Working against him", "Offsetting",
                  "Path to targets", "Entrenched prime",
                  "From starter to change of pace in one signing",
                  "Calls on this card are frozen as made on Mar 12",
                  "Showing 13 of 13 transactions", "39 player stock calls",
                  "Major Stock Up", "RETIREMENT WATCH", "FRANCHISE TAG",
                  "Team impact grades", "C room", "A room"):
        assert probe in body, probe
    # The public (stored-feed) render carries none of the mock panels:
    # the stored feed has no glance/map data, so nothing is invented.
    # (Assert on markup: the page <script> legitimately names the map
    # classes for the Carries/Yards toggle.)
    import re as _re
    live = build_impact_tracker_body(2026, preview=False)
    live_markup = _re.sub(r"<script>.*?</script>", "", live, flags=_re.S)
    assert "it-card-glance" not in live_markup
    assert "it-card-map" not in live_markup
    assert "Working for him" not in live


def test_preview_dummy_data_isolated_from_stored_feed():
    from dashboard_services.impact_tracker import feed, preview_data
    stored = feed.load_feed()
    before = [ev["id"] for ev in stored["events"]]
    assert not any(eid.startswith("preview-") for eid in before)
    merged = preview_data.preview_feed(stored)
    assert merged["preview"] is True
    assert merged["events"][0]["id"].startswith("preview-")
    preview_evs = [ev for ev in merged["events"]
                   if ev["id"].startswith("preview-")]
    labels = {sub["label"] for ev in preview_evs for sub in ev["subjects"]}
    # The mock's own label set, including its Major variants (preview
    # only; the shipped feed taxonomy stays the four ALLOWED_LABELS).
    assert labels <= ALLOWED_LABELS | {"Major Stock Up", "Major Stock Down"}
    assert {"Stock Up", "Stock Down", "Balanced"} <= labels
    assert len(preview_evs) == 13
    assert sum(len(ev["subjects"]) for ev in preview_evs) == 39
    assert len(merged["events"]) == 13  # preview is the mock dataset only
    # The preview carries the mock's own sample transactions.
    headlines = " ".join(ev["headline"] for ev in preview_evs)
    assert "Kenneth Walker III signs with Kansas City" in headlines
    assert "Jeremiyah Love drafted by Arizona" in headlines
    assert "George Pickens franchise tagged by Dallas" in headlines
    assert "Carolina hires a pass first head coach" in headlines
    love = next(ev for ev in preview_evs if ev["id"] == "preview-mock-love")
    assert [s["name"] for s in love["subjects"]] == [
        "Jeremiyah Love", "Trey Benson", "Tyler Allgeier", "Kyler Murray"]
    for ev in preview_evs:
        for sub in ev["subjects"]:
            assert sub["evidence"] and sub["trigger"]
            assert not any("delta" in k for k in sub)
    # The stored feed object and file are untouched by a preview.
    assert [ev["id"] for ev in stored["events"]] == before
    assert "preview" not in feed.load_feed()


def test_page_matches_mock_layout(offline_client):
    r = offline_client.get("/sleeper/2026/123456789/impact-tracker")
    assert r.status_code == 200
    body = r.get_data(as_text=True)
    # Standalone header, filter bar and counts line, as in the mock.
    assert "it-page-head" in body and "Calls updated" in body
    assert "it-filterbar" in body and "All moves" in body and "Signings" in body
    assert "Search a player or team" in body
    assert "Showing 38 of 38 transactions" in body
    assert "110 player stock calls" in body
    # Collapsed heads carry affected counts and the main player's pill.
    assert "affected" in body and "it-pill-head" in body
    assert "FREE AGENT SIGNING" in body or "TRADE" in body
    # Sections derived from the stored feed, below the cards.
    assert "Stock board" in body and "Team impact" in body
    assert "How stock calls are made" in body
    # Mock section order: How comes before the board and team sections.
    assert (body.index("How stock calls are made")
            < body.index("Stock board") < body.index("Team impact"))
    assert ">Step 1<" in body and '<div class="t">Role</div>' in body and "Ripples face a higher bar" in body
    # At a Glance is real feed aggregates only; no invented team grades.
    # (Checked on the markup: the inlined critical CSS legitimately
    # carries the class name for the preview's mock teams.)
    import re as _re
    markup = _re.sub(r"<style.*?</style>", "", body, flags=_re.S)
    assert "At a Glance" in body and "Transactions tracked" in body
    assert "it-team-grade" not in markup
    # One-for-one mock chrome: format toggles, Coaching/Status pills,
    # My leagues only, and the from-to meta line on card heads.
    assert "Superflex" in body and "My leagues only" in body
    assert 'data-filter="Coaching"' in body and 'data-filter="Status"' in body
    assert "Indianapolis" in body and "it-arrow" in body
    assert "Kansas City" in body


def test_meta_line_renders_mock_style():
    from dashboard_services.pages.impact_tracker_page import _meta_html
    ev = {"detail": "In-season trade, Indianapolis to Kansas City, for a pick."}
    out = _meta_html(ev)
    assert "it-arrow" in out and "<strong" in out
    assert "Indianapolis" in out and "Kansas City" in out


def test_board_and_teams_derive_from_feed():
    from dashboard_services.impact_tracker import feed
    from dashboard_services.pages.impact_tracker_page import (
        _board_html, _teams_html)
    data = feed.load_feed()
    board = _board_html(data["events"])
    n_up = sum(1 for ev in data["events"] for s in ev["subjects"]
               if s["label"] == "Stock Up")
    assert board.count("Stock Up") >= 1 and n_up == 44
    teams = _teams_html(data["events"])
    assert "KC" in teams and "Counts only, no grades" in teams


def test_page_and_api_admin_preview_in_season(offline_client, monkeypatch):
    import app
    monkeypatch.setattr(app, "get_nfl_state", lambda: {
        "season": "2026", "season_type": "regular", "week": 3, "display_week": 3})
    monkeypatch.setattr(app, "_impact_tracker_admin_preview", lambda: True)
    r = offline_client.get("/sleeper/2026/123456789/impact-tracker")
    assert r.status_code == 200
    body = r.get_data(as_text=True)
    assert "Admin preview" in body
    assert "mock's sample data" in body
    assert "it-wrap" in body  # centered column, never full width
    assert "Jeremiyah Love drafted by Arizona" in body
    assert "Kenneth Walker" in body  # stored feed still renders below the mock data
    api = offline_client.get("/api/impact-tracker")
    assert api.status_code == 200
    payload = api.get_json()
    assert payload["preview"] is True
    assert payload["events"][0]["id"].startswith("preview-")


def test_empty_state_when_no_calls(offline_client, monkeypatch):
    import dashboard_services.impact_tracker.feed as feed_mod
    monkeypatch.setattr(feed_mod, "load_feed", lambda: None)
    r = offline_client.get("/sleeper/2026/123456789/impact-tracker")
    assert r.status_code == 200
    body = r.get_data(as_text=True)
    assert "No tracked moves yet" in body
    assert "it-pill" not in body  # no fake or sample calls rendered
