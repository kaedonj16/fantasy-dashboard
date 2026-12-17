"""Class Strength endpoint: segment aggregates, ordering bases, gates.

The view orders each class's graded population and cuts ranks 1-48
into twelve 4-pick segments (the four rounds of a 12-team rookie
draft, each split early/mid/late); cells always aggregate GRADES.
Ordering basis per class x view: ADP when the production rookie
series covers >= 6 of the population, else VALUE when any population
player has a live dynasty value, else GRADE. Has-value is a
serve-time test (draft_confirmed + stored sleeper_id + present with
value > 0 in the live main-pool value map) — never the stored
rookie_value snapshot. Archive classes are grade regime permanently.
Each block also carries an overall class rank for the view: classes
ordered by the mean grade of their top 48, ties on the R1-early
segment mean, then the newer class first. The payload's posmap cuts
each position's top-12 mean grade per class x format from the same
blocks (SF cells run the block builder on the SF series/values).
"""

import pytest

pytest.importorskip("flask")
pytest.importorskip("pandas")

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dashboard_services import rookie_api


def _p(name, pos="WR", grade=80.0, sid=None, v1=None, vsf=None):
    return {"name": name, "pos": pos, "grade": grade,
            "adp_sid": sid, "v1": v1, "vsf": vsf}


@pytest.fixture
def flat_translation(monkeypatch):
    """Deterministic translation key (grade x 10) so block-logic
    tests isolate ordering/banding from the real value curve. The
    real translation is exercised separately below."""
    monkeypatch.setattr(
        rookie_api, "_cs_translation_value",
        lambda grade, position, is_sf: float(grade) * 10.0)


# ── Band aggregates ──────────────────────────────────────────────────

def test_band_aggregates_from_grades(flat_translation):
    pop = [_p(f"W{i:02d}", grade=100.0 - i) for i in range(25)]
    blk = rookie_api._cs_view_block(pop, False, {})
    assert blk["basis"] == "grade"
    assert blk["n"] == 25
    # Twelve 4-pick segments over the grade-ordered grades 100..76:
    # six full segments, one single (76), five empty.
    assert len(blk["bands"]) == 12
    assert blk["bands"][0] == {"mean": 98.5, "n": 4,
                               "med": 98.5, "best": 100.0}
    assert blk["bands"][1] == {"mean": 94.5, "n": 4,
                               "med": 94.5, "best": 96.0}
    assert blk["bands"][2] == {"mean": 90.5, "n": 4,
                               "med": 90.5, "best": 92.0}
    assert blk["bands"][3] == {"mean": 86.5, "n": 4,
                               "med": 86.5, "best": 88.0}
    assert blk["bands"][4] == {"mean": 82.5, "n": 4,
                               "med": 82.5, "best": 84.0}
    assert blk["bands"][5] == {"mean": 78.5, "n": 4,
                               "med": 78.5, "best": 80.0}
    assert blk["bands"][6] == {"mean": 76.0, "n": 1,
                               "med": 76.0, "best": 76.0}
    for b in blk["bands"][7:]:
        assert b == {"mean": None, "n": 0, "med": None, "best": None}
    assert blk["curve48"] == [100.0 - i for i in range(25)]
    assert blk["n90"] == 11 and blk["n80"] == 21 and blk["n70"] == 25
    assert blk["med20"] == 90.5
    assert [p[0] for p in blk["players"][:3]] == ["W00", "W01", "W02"]
    # Grade regime: no ADP, no value rides the player lines.
    assert all(p[3] is None and p[4] is None for p in blk["players"])


def test_empty_bands_are_dashes(flat_translation):
    pop = [_p("A", grade=90.0), _p("B", grade=85.0),
           _p("C", grade=80.0), _p("D", grade=75.0)]
    blk = rookie_api._cs_view_block(pop, False, {})
    # All four players land in the R1-early segment (ranks 1-4).
    assert blk["bands"][0] == {"mean": 82.5, "n": 4,
                               "med": 82.5, "best": 90.0}
    for b in blk["bands"][1:]:
        assert b == {"mean": None, "n": 0, "med": None, "best": None}
    assert len(blk["curve48"]) == 4
    assert blk["med20"] == 82.5


# ── Grade regime ordering: the real translation ─────────────────────

def test_all_view_grade_regime_uses_translation():
    """Equal grades: in 1QB the WR's translation beats the QB's
    (QB -20); in SF the QB's beats the WR's (QB +90). This is the
    site's own value translation of the grade, not raw grade order."""
    pop = [_p("Qb", pos="QB", grade=93.5), _p("Wr", pos="WR", grade=93.5)]
    blk1 = rookie_api._cs_view_block(pop, False, {})
    assert blk1["basis"] == "grade"
    assert [p[0] for p in blk1["players"]] == ["Wr", "Qb"]
    blksf = rookie_api._cs_view_block(pop, True, {})
    assert [p[0] for p in blksf["players"]] == ["Qb", "Wr"]


def test_position_view_grade_regime_is_grade_order(flat_translation):
    pop = [_p("Lo", pos="RB", grade=70.0), _p("Hi", pos="RB", grade=95.0),
           _p("Mid", pos="RB", grade=82.0)]
    blk = rookie_api._cs_view_block(pop, False, {})
    assert [p[0] for p in blk["players"]] == ["Hi", "Mid", "Lo"]


# ── Value regime ─────────────────────────────────────────────────────

def test_value_regime_flips_order_and_labels_basis(flat_translation):
    """A live main value outranks the grade translation on the same
    0-999 scale, and one valued player flips the class x view label
    to VALUE. The valued player's line carries his value; the
    grade-regime player's line does not invent one."""
    pop = [_p("Graded", grade=95.0),
           _p("Valued", grade=80.0, v1=990.0)]
    blk = rookie_api._cs_view_block(pop, False, {})
    assert blk["basis"] == "value"
    assert [p[0] for p in blk["players"]] == ["Valued", "Graded"]
    assert blk["players"][0][4] == 990
    assert blk["players"][1][4] is None
    # Cells still aggregate grades: the top band's mean is the mean of
    # the two grades in value order, not of values.
    assert blk["bands"][0]["mean"] == 87.5


def test_value_test_is_per_format(flat_translation):
    """A player valued only in 1QB is grade regime in the SF view:
    his key there is the SF translation, not his 1QB value."""
    pop = [_p("OneWay", grade=60.0, v1=990.0, vsf=None),
           _p("Steady", grade=95.0)]
    blk_sf = rookie_api._cs_view_block(pop, True, {})
    assert blk_sf["basis"] == "grade"
    assert [p[0] for p in blk_sf["players"]] == ["Steady", "OneWay"]
    assert blk_sf["players"][1][4] is None
    blk_1qb = rookie_api._cs_view_block(pop, False, {})
    assert blk_1qb["basis"] == "value"
    assert blk_1qb["players"][0][0] == "OneWay"


# ── ADP basis + coverage gate ────────────────────────────────────────

def _adp_pop(n_in_series, n_total=10):
    pop = []
    for i in range(n_total):
        sid = f"s{i}" if i < n_in_series else None
        pop.append(_p(f"P{i}", grade=70.0 + i, sid=sid))
    series = {f"s{i}": float(i + 1) for i in range(n_in_series)}
    return pop, series


def test_adp_coverage_gate(flat_translation):
    pop, series = _adp_pop(5)
    blk = rookie_api._cs_view_block(pop, False, series)
    assert blk["basis"] == "grade"  # 5 < 6: the gate holds
    pop, series = _adp_pop(6)
    blk = rookie_api._cs_view_block(pop, False, series)
    assert blk["basis"] == "adp"


def test_adp_ordering_members_first_then_key(flat_translation):
    pop, series = _adp_pop(6, n_total=8)
    blk = rookie_api._cs_view_block(pop, False, series)
    names = [p[0] for p in blk["players"]]
    # Series members by ADP (s0 pick 1 .. s5 pick 6), then the two
    # non-members by ordering key (grade x 10): P7 (77) over P6 (76).
    assert names == ["P0", "P1", "P2", "P3", "P4", "P5", "P7", "P6"]
    # ADP numbers ride only on series members' lines.
    assert blk["players"][0][3] == 1.0
    assert blk["players"][6][3] is None


def test_adp_numbers_hidden_outside_adp_basis(flat_translation):
    pop, series = _adp_pop(3)
    blk = rookie_api._cs_view_block(pop, False, series)
    assert blk["basis"] == "grade"
    assert all(p[3] is None for p in blk["players"])


# ── Has-value gate at assembly (the false-namesake guard) ───────────

class _FakeResult:
    def __init__(self, rows):
        self._rows = rows

    def fetchall(self):
        return self._rows


class _FakeConn:
    def __init__(self, rows):
        self._rows = rows

    def execute(self, sql, params=None):
        return _FakeResult(self._rows)


class _FakeCtx:
    def __init__(self, rows):
        self._rows = rows

    def __enter__(self):
        return _FakeConn(self._rows)

    def __exit__(self, *exc):
        return False


def test_has_value_gate(monkeypatch):
    rows = [
        # Drafted + linked + valued: has-value in both formats.
        {"name": "Drafted", "position": "RB", "sleeper_id": "111",
         "draft_confirmed": True, "prospect_score": 90.0},
        # Linked but NOT draft-confirmed (false namesake): never.
        {"name": "Namesake", "position": "WR", "sleeper_id": "222",
         "draft_confirmed": False, "prospect_score": 88.0},
        # Drafted + linked but the pool prices him at 0: no value.
        {"name": "Zeroed", "position": "TE", "sleeper_id": "333",
         "draft_confirmed": True, "prospect_score": 70.0},
        # Drafted, never linked: no value.
        {"name": "Unlinked", "position": "QB", "sleeper_id": None,
         "draft_confirmed": True, "prospect_score": 85.0},
    ]
    monkeypatch.setattr("dashboard_services.db.get_conn",
                        lambda: _FakeCtx(rows))
    mv_map = {"111": {"value": 541.0, "sf_value": 600.0},
              "222": {"value": 800.0, "sf_value": 900.0},
              "333": {"value": 0.0, "sf_value": 0.0}}
    players = rookie_api._cs_live_class_players(2026, mv_map, ({}, {}))
    by_name = {p["name"]: p for p in players}
    assert by_name["Drafted"]["v1"] == 541.0
    assert by_name["Drafted"]["vsf"] == 600.0
    assert by_name["Namesake"]["v1"] is None
    assert by_name["Namesake"]["vsf"] is None
    assert by_name["Zeroed"]["v1"] is None
    assert by_name["Unlinked"]["v1"] is None
    # The stored id still bridges ADP membership for the drafted set.
    assert by_name["Drafted"]["adp_sid"] == "111"


def test_archive_players_never_carry_values(monkeypatch):
    monkeypatch.setattr(rookie_api, "_archive_store_rows", lambda year: [
        {"player_name": "Old Timer", "position": "WR",
         "prospect_score": 91.0},
        {"player_name": "No Grade", "position": "RB",
         "prospect_score": None},
    ])
    players = rookie_api._cs_archive_class_players(2020, ({}, {}))
    assert len(players) == 1
    assert players[0]["v1"] is None and players[0]["vsf"] is None
    assert players[0]["grade"] == 91.0


# ── Payload assembly + route ─────────────────────────────────────────

def _fake_payload_env(monkeypatch):
    import types
    fake_pipeline = types.ModuleType("data_building.rookie_pipeline.pipeline")
    fake_pipeline.get_active_rookie_class = lambda: 2027
    monkeypatch.setitem(
        sys.modules, "data_building.rookie_pipeline.pipeline",
        fake_pipeline)
    monkeypatch.setattr(rookie_api, "_cs_mv_map", lambda: {})
    monkeypatch.setattr(rookie_api, "_cs_bridge_maps", lambda: ({}, {}))
    monkeypatch.setattr(rookie_api, "_cs_adp_series",
                        lambda year, is_sf: {})

    def live(year, mv_map, maps):
        if year == 2027:
            return [_p("Top Prospect", pos="WR", grade=98.0),
                    _p("Second", pos="QB", grade=93.0)]
        return []

    monkeypatch.setattr(rookie_api, "_cs_live_class_players", live)
    monkeypatch.setattr(rookie_api, "_cs_archive_class_players",
                        lambda year, maps: [])


def test_payload_shape(monkeypatch):
    _fake_payload_env(monkeypatch)
    payload = rookie_api._build_class_strength_payload()
    assert payload["classes"] == [2027]
    assert payload["live"] == [2027]
    blk = payload["views"]["ALL"]["1QB"]["2027"]
    assert blk["n"] == 2 and blk["bands"][0]["n"] == 2
    assert blk["qb80"] == 1 and blk["qb70"] == 1
    assert payload["views"]["QB"]["2027"]["n"] == 1
    assert payload["views"]["TE"]["2027"]["bands"][0]["mean"] is None
    assert len(payload["avg"]["ALL|1QB"]) == 48
    assert payload["avg"]["ALL|1QB"][0] == blk["curve48"][0]
    # Positional map: the lone WR and QB carry their own grades as
    # top-12 means of one; the empty positions are honest nulls.
    pm1 = payload["posmap"]["1QB"]["2027"]
    assert pm1["WR"]["mean"] == 98.0 and pm1["WR"]["n"] == 1
    assert pm1["WR"]["total"] == 1
    assert pm1["QB"]["mean"] == 93.0
    assert pm1["RB"]["mean"] is None and pm1["RB"]["n"] == 0
    assert pm1["TE"]["players"] == []
    assert payload["posmap"]["SF"]["2027"]["WR"]["mean"] == 98.0


# ── Overall class rank (top-48 mean) ────────────────────────────────

def _blocks_from_curves(curves):
    """{year_str: block} carrying only an ordered curve — the single
    input _cs_assign_overall_ranks reads."""
    return {str(y): {"curve48": list(c)} for y, c in curves.items()}


def test_overall_rank_orders_by_top48_mean():
    blocks = _blocks_from_curves({
        2027: [90.0] * 48,                       # top-48 mean 90
        2026: [95.0] * 10 + [80.0] * 38,         # 83.125
        2025: [70.0] * 48,                       # 70
    })
    rookie_api._cs_assign_overall_ranks(blocks)
    assert blocks["2027"]["overall_rank"] == 1
    assert blocks["2026"]["overall_rank"] == 2
    assert blocks["2025"]["overall_rank"] == 3


def test_overall_rank_tie_breaks_segment_then_year():
    # All three classes share the top-48 mean 76.25 (sum 3660).
    a = [90.0] * 4 + [75.0] * 44            # R1-early mean 90
    b = [80.0] * 4 + [76.0] * 40 + [75.0] * 4   # R1-early mean 80
    blocks = _blocks_from_curves({2026: a, 2027: b, 2025: list(b)})
    rookie_api._cs_assign_overall_ranks(blocks)
    # 2026 wins the tie on the R1-early segment mean despite being
    # older; 2027 and 2025 are identical curves, so the newer class
    # takes the better rank.
    assert blocks["2026"]["overall_rank"] == 1
    assert blocks["2027"]["overall_rank"] == 2
    assert blocks["2025"]["overall_rank"] == 3


def test_overall_rank_short_class_uses_all_it_has():
    blocks = _blocks_from_curves({
        2027: [88.0] * 4,      # only 4 graded players: measured on 4
        2026: [85.0] * 48,
        2025: [],              # no graded players in the view: no rank
    })
    rookie_api._cs_assign_overall_ranks(blocks)
    assert blocks["2027"]["overall_rank"] == 1
    assert blocks["2026"]["overall_rank"] == 2
    assert blocks["2025"]["overall_rank"] is None


def test_payload_overall_ranks_all_views(monkeypatch):
    _fake_payload_env(monkeypatch)
    payload = rookie_api._build_class_strength_payload()
    view_blocks = [payload["views"]["ALL"]["1QB"],
                   payload["views"]["ALL"]["SF"],
                   payload["views"]["QB"], payload["views"]["RB"],
                   payload["views"]["WR"], payload["views"]["TE"]]
    for blocks in view_blocks:
        assert "overall_rank" in blocks["2027"]
    # The lone class ranks first wherever it has graded players and
    # carries no rank in the views where it has none.
    assert payload["views"]["ALL"]["1QB"]["2027"]["overall_rank"] == 1
    assert payload["views"]["ALL"]["SF"]["2027"]["overall_rank"] == 1
    assert payload["views"]["QB"]["2027"]["overall_rank"] == 1
    assert payload["views"]["WR"]["2027"]["overall_rank"] == 1
    assert payload["views"]["RB"]["2027"]["overall_rank"] is None
    assert payload["views"]["TE"]["2027"]["overall_rank"] is None


# ── Positional strength cells ────────────────────────────────────────

def test_pos_cell_top12_mean(flat_translation):
    pop = [_p(f"R{i:02d}", pos="RB", grade=100.0 - i) for i in range(15)]
    cell = rookie_api._cs_pos_cell(
        rookie_api._cs_view_block(pop, False, {}))
    assert cell["basis"] == "grade"
    assert cell["n"] == 12 and cell["total"] == 15
    # Top 12 of grades 100..86 are 100..89: mean 94.5. The three
    # below the cut never touch the cell.
    assert cell["mean"] == 94.5
    assert [p[0] for p in cell["players"]] == [
        f"R{i:02d}" for i in range(12)]


def test_pos_cell_averages_what_exists(flat_translation):
    pop = [_p("Only", pos="TE", grade=88.0),
           _p("Two", pos="TE", grade=80.0)]
    cell = rookie_api._cs_pos_cell(
        rookie_api._cs_view_block(pop, False, {}))
    assert cell["n"] == 2 and cell["total"] == 2
    assert cell["mean"] == 84.0


def test_pos_cell_sf_reorders_qb_top12(flat_translation):
    """13 QBs graded 100 down to 88; the weakest carries an SF value
    only. In 1QB the cell is the straight grade top 12; in SF his
    value jumps him into the 12 and bumps the 89 out — the mean
    moves even though no grade changed."""
    pop = [_p(f"Q{i:02d}", pos="QB", grade=100.0 - i)
           for i in range(13)]
    pop[-1]["vsf"] = 990.0
    cell_1qb = rookie_api._cs_pos_cell(
        rookie_api._cs_view_block(pop, False, {}))
    cell_sf = rookie_api._cs_pos_cell(
        rookie_api._cs_view_block(pop, True, {}))
    assert cell_1qb["basis"] == "grade"
    assert cell_1qb["mean"] == 94.5  # grades 100..89
    assert "Q12" not in [p[0] for p in cell_1qb["players"]]
    assert cell_sf["basis"] == "value"
    # SF top 12: grades 100..90 plus the valued 88 -> 1133 / 12.
    assert cell_sf["mean"] == 94.42
    names_sf = [p[0] for p in cell_sf["players"]]
    assert "Q12" in names_sf and "Q11" not in names_sf


def test_route_serves_and_caches(monkeypatch):
    from flask import Flask
    calls = {"n": 0}

    def builder():
        calls["n"] += 1
        return {"classes": [2027], "live": [2027],
                "views": {}, "avg": {}}

    monkeypatch.setattr(rookie_api, "_build_class_strength_payload",
                        builder)
    rookie_api._cs_cache["data"] = None
    rookie_api._cs_cache["ts"] = 0.0
    app = Flask(__name__)
    app.register_blueprint(rookie_api.rookie_bp)
    client = app.test_client()
    r1 = client.get("/api/prospects/class-strength")
    assert r1.status_code == 200
    assert r1.get_json()["classes"] == [2027]
    r2 = client.get("/api/prospects/class-strength")
    assert r2.status_code == 200
    assert calls["n"] == 1  # second hit served from the TTL cache
    rookie_api._cs_cache["data"] = None


def _wire_block(**over):
    block = {"basis": "grade", "bands": [], "players": [["A", "WR", 90.0,
             None, None]], "curve48": [90.0, 80.0], "med20": 85.0,
             "n90": 1, "n80": 2, "n70": 3, "qb80": 0, "qb70": 0,
             "overall_rank": 1}
    block.update(over)
    return block


def _wire_payload():
    cell = {"mean": 84.0, "n": 1, "total": 1, "basis": "grade",
            "players": [["A", "WR", 90.0, None, None]]}
    return {"classes": [2027], "live": [2027],
            "views": {"ALL": {"1QB": {"2027": _wire_block()},
                              "SF": {"2027": _wire_block()}},
                      "WR": {"2027": _wire_block()}},
            "avg": {"ALL|1QB": [88.0, 70.0], "WR": [91.0]},
            "posmap": {"1QB": {"2027": {"WR": dict(cell)}},
                       "SF": {"2027": {"WR": dict(cell)}}}}


def _cs_client(monkeypatch, payload):
    from flask import Flask
    calls = {"n": 0}

    def builder():
        calls["n"] += 1
        return payload

    monkeypatch.setattr(rookie_api, "_build_class_strength_payload",
                        builder)
    rookie_api._cs_cache["data"] = None
    rookie_api._cs_cache["ts"] = 0.0
    app = Flask(__name__)
    app.register_blueprint(rookie_api.rookie_bp)
    return app.test_client(), calls


def test_route_strips_lazy_and_duplicate_fields(monkeypatch):
    """The wire shape sheds what the first paint never uses: shape
    curves and average curves (lazy, on the curves route) and the
    positional map's 1QB player lists (they duplicate the position
    blocks' top 12). SF cells keep theirs — no SF blocks ship."""
    payload = _wire_payload()
    client, calls = _cs_client(monkeypatch, payload)
    body = client.get("/api/prospects/class-strength").get_json()
    assert "avg" not in body
    blk = body["views"]["ALL"]["1QB"]["2027"]
    assert "curve48" not in blk and blk["med20"] == 85.0
    assert "curve48" not in body["views"]["WR"]["2027"]
    assert "players" not in body["posmap"]["1QB"]["2027"]["WR"]
    assert body["posmap"]["SF"]["2027"]["WR"]["players"]
    # The internal build keeps everything: stripping is serve-time.
    internal = rookie_api._build_class_strength_payload()
    assert internal["views"]["WR"]["2027"]["curve48"] == [90.0, 80.0]
    assert internal["posmap"]["1QB"]["2027"]["WR"]["players"]
    assert internal["avg"]["WR"] == [91.0]
    rookie_api._cs_cache["data"] = None


def test_curves_route_serves_lazy_payload(monkeypatch):
    payload = _wire_payload()
    client, calls = _cs_client(monkeypatch, payload)
    client.get("/api/prospects/class-strength")
    body = client.get("/api/prospects/class-strength/curves").get_json()
    assert body["curves"]["ALL|1QB"]["2027"] == [90.0, 80.0]
    assert body["curves"]["ALL|SF"]["2027"] == [90.0, 80.0]
    assert body["curves"]["WR"]["2027"] == [90.0, 80.0]
    assert body["avg"] == {"ALL|1QB": [88.0, 70.0], "WR": [91.0]}
    assert calls["n"] == 1  # both routes share the one cached build
    rookie_api._cs_cache["data"] = None


def test_stale_payload_served_while_rebuild_runs(monkeypatch):
    """Past the TTL a request serves the stale payload immediately
    and the rebuild lands in the background; only an empty cache
    builds inline."""
    import time as _time
    old = _wire_payload()
    new = _wire_payload()
    new["classes"] = [2028]
    client, calls = _cs_client(monkeypatch, new)
    rookie_api._cs_cache["data"] = old
    rookie_api._cs_cache["ts"] = _time.time() - (
        rookie_api.CS_CACHE_TTL_SECONDS + 60)
    body = client.get("/api/prospects/class-strength").get_json()
    assert body["classes"] == [2027]  # stale, served without waiting
    deadline = _time.time() + 5
    while _time.time() < deadline:
        if rookie_api._cs_cache["data"] is new:
            break
        _time.sleep(0.02)
    assert rookie_api._cs_cache["data"] is new
    assert calls["n"] == 1
    body = client.get("/api/prospects/class-strength").get_json()
    assert body["classes"] == [2028]
    rookie_api._cs_cache["data"] = None


def test_translation_value_memoized(monkeypatch):
    """The grade->value translation is a pure function of
    (grade, position, format); repeat calls must not re-run the
    calibrated curve (it was the build's dominant CPU cost)."""
    from data_building.rookie_pipeline import value_translation
    calls = {"n": 0}
    real = value_translation.translate_score_to_value

    def counting(prospect, player):
        calls["n"] += 1
        return real(prospect, player)

    monkeypatch.setattr(value_translation,
                        "translate_score_to_value", counting)
    v1 = rookie_api._cs_translation_value(61.37, "RB", False)
    v2 = rookie_api._cs_translation_value(61.37, "RB", False)
    assert v1 == v2 and calls["n"] == 1
    rookie_api._cs_translation_value(61.37, "RB", True)
    assert calls["n"] == 2  # the other format is its own key


# ── Page smoke ───────────────────────────────────────────────────────

def test_page_carries_class_strength_view():
    from dashboard_services.pages.rookies_page import build_prospects_body
    body = build_prospects_body()
    assert "Class strength" in body
    assert 'id="rk-panel-class"' in body
    assert 'id="csPop"' in body
    assert "csSetView('class')" in body
    # The map header is the rounds layout inside its own scroller:
    # Round 1-4 super-headers over Early/Mid/Late segment labels.
    assert 'class="cs-scroll"' in body
    assert "Round 1" in body and "Round 4" in body
    # Every segment label is a sort header for its column, carrying
    # the caret slot the renderer fills while the column is active.
    assert ('<div data-sort-band="0">Early<span class="cs-caret">'
            '</span></div>') in body
    assert ('<div data-sort-band="11">Late<span class="cs-caret">'
            '</span></div>') in body
    assert body.count("data-sort-band=") == 12
    assert "Overall rank by top-48 mean grade" not in body
    assert "Mean Grade by Rank Band" not in body
    assert "Bands follow rookie ADP" not in body
    # The positional strength section rides below the heat map in
    # its own scroller: Class + QB/RB/WR/TE header over the map host.
    assert 'id="csPosMap"' in body
    # Class Strength filters: position chips with no All chip (no chip
    # selected means every position shows); the format stays a segment.
    assert 'id="csPosSeg"' in body
    assert 'data-pos="ALL"' not in body
    assert 'class="otc-day-filter" data-pos="QB"' in body
    assert 'id="csFmtSeg"' in body
    assert "Positional Strength" in body
    assert "Mean Grade of Top 12" not in body
    assert "Each cell averages" not in body
    # The four position labels are sort headers too, same grammar.
    assert ('<div data-sort-pos="QB">QB<span class="cs-caret">'
            '</span></div>') in body
    assert ('<div data-sort-pos="TE">TE<span class="cs-caret">'
            '</span></div>') in body
    assert body.count("data-sort-pos=") == 4
    # The Players panel and its controls are untouched.
    assert 'id="rk-panel-rankings"' in body
    assert 'id="rkList"' in body


# ── Sortable columns (client-side) ──────────────────────────────────

def _repo_file(*parts):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, *parts), encoding="utf-8") as f:
        return f.read()


def test_sortable_columns_wiring():
    js = _repo_file("static", "prospects.js")
    # Per-map sort state, cycled by header taps on both maps.
    assert "sortHm: null, sortPm: null" in js
    assert 'cycleSort(state.sortHm, "band", key)' in js
    assert 'cycleSort(state.sortPm, "pos", key)' in js
    assert 'querySelectorAll(".cs-hm-seg [data-sort-band]")' in js
    assert 'querySelectorAll(".cs-pm-head [data-sort-pos]")' in js
    # The active column's caret: down for strongest-first, up for
    # weakest-first, rendered by the head renderer.
    assert "renderSortHeads" in js
    assert '"▾"' in js and '"▴"' in js
    # Rows render in the sorted order on both maps.
    assert "sortedClasses(state.sortHm" in js
    assert "sortedClasses(state.sortPm" in js
    # Empty cells land last in BOTH directions: the comparator's
    # empty checks return before the direction is consulted.
    i = js.index("function sortedClasses")
    seg = js[i:i + 900]
    assert "if (ea) return 1;" in seg and "if (eb) return -1;" in seg
    assert seg.index("if (ea) return 1;") < seg.index(
        'sort.dir === "desc"')
    # Changing position or format resets both maps to the default
    # (newest-first) order.
    for fn in ("window.csSetPos", "window.csSetFmt"):
        seg = js[js.index(fn):js.index(fn) + 260]
        assert "state.sortHm = null;" in seg
        assert "state.sortPm = null;" in seg
    # Header affordance + active emphasis live in the cs CSS block,
    # with the site radius tokens only (no pill radius).
    css = _repo_file("static", "dashboard.css")
    assert ("[data-sort-band]" in css and "[data-sort-pos]" in css
            and "cursor: pointer" in css)
    assert ".cs-caret" in css
    assert "border-radius: 999px" not in css


def test_pop_list_rows_never_truncate_the_position_tag():
    # Regression: "Jaxon Smith-Njigba · WR" rendered as
    # "Jaxon Smith-Njigba · …" — the name + position shared one
    # truncating span, so the ellipsis ate the position, and the
    # ADP/value side could squeeze the name side.
    js = _repo_file("static", "prospects.js")
    # Both pop lists wrap the name in its own truncating element,
    # with the position tag as a sibling outside it.
    assert js.count('<span class="pl-name">') == 2
    css = _repo_file("static", "dashboard.css")
    # Only the name truncates; the position tag and the right side
    # never shrink, and the name side can actually shrink (min-width 0).
    assert (".cs-pop .pl-name { overflow: hidden; "
            "text-overflow: ellipsis;") in css
    assert ".cs-pop .pl-pos { flex: 0 0 auto;" in css
    assert "flex: 0 0 auto; }" in css.split(".cs-pop .pl-right")[1][:80]
    assert ".cs-pop .pl-nm { display: inline-flex;" in css
    assert "min-width: 0;" in css.split(".cs-pop .pl-nm")[1][:160]


def test_cells_carry_no_native_title_tooltip():
    # The popover replaced the hover tooltips (unreachable on a
    # phone), but the cells kept their title attributes, so on
    # desktop a native tooltip floats over the open popover and
    # duplicates it. No cs-cell markup may carry a title.
    js = _repo_file("static", "prospects.js")
    assert "cs-cell empty\" title=" not in js
    assert 'cs-cell empty" title=' not in js
    assert "classes in this band\">" not in js
    assert '· #"\n' not in js
    # Every rendered cs-cell opening tag is title-free: the two cell
    # templates (data-cls / data-ppos) close straight after style.
    assert 'data-cls="' in js and 'data-ppos="' in js
    for marker in ('data-cls="', 'data-ppos="'):
        seg = js[js.index(marker):js.index(marker) + 220]
        assert "title=" not in seg
    assert "no prospects in this segment\">" not in js
    assert "no graded prospects at this position" not in js
