"""Dec 28 2026 site-improvement batch: ROS boards, Top Movers copy,
guides index panic card.

Four finds from the Dec 28 live audit, one contract each:

1. The main ROS page must render a real rankings table (the audit's
   text fetch came back with only the explainer). The builder contract
   is pinned here: a populated payload renders player rows on the
   overall board, and the overall board keeps the settled no-PPG
   shape.
2. /top-movers carried two opposite buy/sell instructions: the
   "How to Use" boilerplate said risers are buys and fallers are
   sells, while the editorial below said the reverse for role-first
   moves. The boilerplate now matches the editorial in both formats.
3. The guides index panic card gated on the metrics store's latest
   week having a frozen board, so the published Week 16 board fell
   off /guides the moment the store rolled to Week 17. The index now
   points at the newest frozen board at or below the store's week.
4. ROS K/DEF boards showed no differentiating number and carried
   bye-window advice in a Weeks 16-17 window with no byes. K/DEF now
   print a Proj. PPG column, and the bye paragraphs swap for no-bye
   versions when no ranked row's expected games fall short of the
   window's week count.
"""
import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")


# ── ROS payload helpers ──────────────────────────────────────────────────

def _payload(players, start=16, end=17):
    return {"players": players,
            "window": {"start_week": start, "end_week": end},
            "updated": "December 28, 2026"}


def _skill_payload():
    players, table = {}, []
    for pos, base in (("QB", 24.0), ("RB", 18.0), ("WR", 16.0),
                      ("TE", 11.0)):
        for i in (1, 2):
            pid = f"{pos.lower()}{i}"
            players[pid] = {"ros_ppg": base - i, "ros_total": 2 * (base - i),
                            "ros_games": 2, "ros_sched_rank": 3,
                            "ros_pos_rank": i, "ros_score": base - i}
            table.append({"id": pid, "name": f"{pos} Player {i}",
                          "team": "DET", "position": pos})
    return _payload(players), table


def _defk_payload(position, games=2, start=16, end=17):
    players, table = {}, []
    for i, name in enumerate(("Alpha", "Bravo", "Charlie"), 1):
        pid = f"{position.lower()}{i}"
        players[pid] = {"ros_ppg": 10.0 - i, "ros_total": (10.0 - i) * games,
                        "ros_games": games, "ros_pos_rank": i,
                        "ros_score": 10.0 - i}
        table.append({"id": pid, "name": f"{name} {position}",
                      "team": "DEN", "position": position})
    return _payload(players, start, end), table


# ── 1. Overall ROS board renders rows, keeps the no-PPG shape ───────────

def test_overall_ros_board_renders_player_rows():
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _skill_payload()
    body = build_ros_rankings_body(payload, table)
    for name in ("QB Player 1", "RB Player 1", "WR Player 1", "TE Player 1"):
        assert name in body
    assert body.count('class="rnk-rank"') >= 8
    # The overall board is a plain ranked list: no PPG column there.
    assert "rnk-col-ppg" not in body
    assert "Proj. PPG" not in body


# ── 2. Top Movers copy: one buy/sell instruction, both formats ──────────

@pytest.mark.parametrize("scoring_format", ["dynasty", "redraft"])
def test_top_movers_how_to_use_matches_role_first_editorial(scoring_format):
    from dashboard_services.pages.dynasty_pages import build_risers_fallers_body

    movers = {"risers": [], "fallers": [],
              "latest_date": "2026-12-28", "comparison_date": "2026-12-21"}
    body = build_risers_fallers_body(movers, scoring_format=scoring_format)
    assert "Risers are buy candidates" not in body
    assert "Fallers are sell candidates" not in body
    assert "Start with the role, not the arrow" in body
    assert "selling window" in body
    assert "buying window" in body


# ── 3. Guides index panic card follows the newest frozen board ──────────

def _fake_panic_guide(season, week):
    return {"title": f"Panic Meter: Week {week}",
            "summary": "The board.",
            "published": "2026-12-28", "updated": "2026-12-28",
            "category": "Weekly Decisions", "body": "<p>board</p>"}


def test_guides_index_shows_panic_card_for_newest_frozen_board(
        offline_client, monkeypatch):
    import routes.public_bp as public_bp
    from dashboard_services import claims_history, panic_meter

    monkeypatch.setattr(public_bp, "_panic_season", lambda: 2026)
    # The metrics store has rolled to Week 17; the newest frozen board
    # is still Week 16 (the Dec 28 live shape).
    monkeypatch.setattr(panic_meter, "current_board_week", lambda s: 17)
    monkeypatch.setattr(claims_history, "latest_panic_board_week",
                        lambda season, max_week=None: 16)
    monkeypatch.setattr(panic_meter, "guide_for_week", _fake_panic_guide)

    html = offline_client.get("/guides").get_data(as_text=True)
    assert "/guides/panic-meter-week-16" in html
    assert "Panic Meter: Week 16" in html


def test_guides_index_omits_panic_card_when_no_board_frozen(
        offline_client, monkeypatch):
    import routes.public_bp as public_bp
    from dashboard_services import claims_history, panic_meter

    monkeypatch.setattr(public_bp, "_panic_season", lambda: 2026)
    monkeypatch.setattr(panic_meter, "current_board_week", lambda s: 17)
    monkeypatch.setattr(claims_history, "latest_panic_board_week",
                        lambda season, max_week=None: None)
    monkeypatch.setattr(panic_meter, "guide_for_week", _fake_panic_guide)

    html = offline_client.get("/guides").get_data(as_text=True)
    # No generated-board card (the static Week 9 edition's own card is
    # a different slug and stays).
    assert "/guides/panic-meter-week-16" not in html
    assert "Panic Meter: Week 16" not in html


# ── 4. K/DEF: Proj. PPG column + bye copy gated on the window ───────────

@pytest.mark.parametrize("position", ["DEF", "K"])
def test_def_k_board_shows_proj_ppg(position):
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _defk_payload(position)
    body = build_ros_rankings_body(payload, table, position=position)
    assert "Proj. PPG" in body
    assert "rnk-col-ppg" in body
    assert ">9.0</td>" in body  # Alpha's ros_ppg, one decimal
    assert ">7.0</td>" in body  # Charlie's ros_ppg


@pytest.mark.parametrize("position", ["DEF", "K"])
def test_def_k_no_bye_window_drops_bye_advice(position):
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    payload, table = _defk_payload(position, games=2, start=16, end=17)
    body = build_ros_rankings_body(payload, table, position=position)
    assert "No team has a bye in this window" in body
    assert "a bye that lands inside your window" not in body
    assert "whose bye sits in your semifinal" not in body
    assert "whose bye is outside" not in body
    assert "carry a second kicker for a bye" not in body
    assert "with no bye in your window" not in body


@pytest.mark.parametrize("position", ["DEF", "K"])
def test_def_k_bye_window_keeps_bye_advice(position):
    from dashboard_services.pages.dynasty_pages import build_ros_rankings_body

    # Weeks 12-17 with one row a game short: a bye sits inside the
    # window, so the bye copy is the correct copy and stays.
    payload, table = _defk_payload(position, games=6, start=12, end=17)
    payload["players"][f"{position.lower()}3"]["ros_games"] = 5
    body = build_ros_rankings_body(payload, table, position=position)
    assert "No team has a bye in this window" not in body
    if position == "DEF":
        assert "a bye that lands inside your window" in body
    else:
        assert "whose bye is outside" in body
