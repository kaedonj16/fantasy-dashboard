"""Tests for the weekly draft big-board snapshots: parsers on
synthetic pages shaped like each source, the layout-change floor,
de-duplication, and the run loop's keep-going behaviour."""

import pytest

pytest.importorskip("bs4")

from data_building.rookie_pipeline import draft_board_snapshots as B  # noqa: E402


def _stm_page(n=3, year=2027):
    tiers = ["Generational", "Second round", "Undrafted"]
    rows = []
    for i in range(1, n + 1):
        tier = tiers[(i - 1) % 3]
        rows.append(
            f'<tr data-rank="{i}" data-pos="{"WR" if i % 2 else "S"}" '
            f'data-ht="74" data-wt="200" data-model="88.0" data-start="50">'
            f'<td class="cmp"></td><td class="rk col-rank">{i}</td>'
            f'<td class="nm"><a href="/player/p{i}">Player {chr(64 + i)} Jr.</a></td>'
            f'<td>WR</td><td>School {i}</td><td>88.0</td>'
            f'<td class="col-tier"><span class="tier">{tier}</span></td></tr>')
    return (f"<html><head><title>{year} NFL Draft Big Board | {n} Prospects"
            f"</title></head><body><table><thead><tr><th>Rank</th></tr>"
            f"</thead><tbody>{''.join(rows)}</tbody></table></body></html>")


def _pfn_page(n=3):
    heads = ["# Rank", "Player", "Pos Position", "Avg", "PFN", "CBS",
             "ESPN", "Foster", "Athletic", "The Ringer", "Yahoo",
             "Mock ADP", "Spread", "Details"]
    body = []
    for i in range(1, n + 1):
        cells = [str(i),
                 f'<a href="/p{i}">Guy {chr(64 + i)}</a><span class="max-sm:hidden">'
                 f'Uni {i}</span>',
                 "SAF2" if i == 2 else "RB1", f"{i + 0.5}", str(i),
                 "Not ranked", str(i + 1), str(i), "Not ranked",
                 str(i), str(i), "Not ranked" if i == 3 else f"{i * 2.0}",
                 "1", ""]
        body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells)
                    + "</tr>")
    th = "".join(f"<th>{h}</th>" for h in heads)
    return ("<html><head><title>Industry Consensus Big Board - 2027 NFL "
            "Draft Rankings</title></head><body><table><thead><tr>"
            f"{th}</tr></thead><tbody>{''.join(body)}</tbody></table>"
            "</body></html>")


class TestParsers:
    def test_stm_fields(self):
        p = B.parse_sticktothemodel(_stm_page())
        assert p["draft_year"] == 2027
        r1, r2, r3 = p["rows"]
        assert (r1["board_rank"], r1["player_name"], r1["position"],
                r1["school"]) == (1, "Player A Jr.", "WR", "School 1")
        assert r1["player_key"] == "playera"
        assert r1["proj_round"] == 1
        assert r2["proj_round"] == 2 and r2["position"] == "S"
        assert r3["proj_round"] is None
        assert r1["extra"]["tier"] == "Generational"

    def test_pfn_fields(self):
        p = B.parse_pfn_consensus(_pfn_page())
        assert p["draft_year"] == 2027
        r1, r2, r3 = p["rows"]
        assert r1["avg_rank"] == 1.5 and r1["mock_adp"] == 2.0
        assert r1["school"] == "Uni 1"
        # "Not ranked" outlets are absent, not zero.
        assert r1["n_sources"] == 5
        assert "CBS" not in r1["extra"]["outlet_ranks"]
        assert r2["position"] == "S"  # SAF2 -> S
        assert r3["mock_adp"] is None

    def test_pfn_missing_table_is_empty(self):
        p = B.parse_pfn_consensus("<html><title>2027 NFL Draft</title></html>")
        assert p["rows"] == []


class TestSnapshot:
    def test_floor_catches_layout_change(self):
        with pytest.raises(B.BoardLayoutError):
            B.snapshot_source("sticktothemodel", html=_stm_page(5))

    def test_dedupe_keeps_best_rank(self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "sticktothemodel", 1)
        page = _stm_page(3).replace("Player C Jr.", "Player A")
        p = B.snapshot_source("sticktothemodel", html=page)
        keys = [r["player_key"] for r in p["rows"]]
        assert keys.count("playera") == 1
        assert p["rows"][0]["board_rank"] == 1

    def test_run_keeps_going_when_one_source_fails(self, monkeypatch):
        monkeypatch.setitem(B.MIN_ROWS, "sticktothemodel", 1)
        monkeypatch.setitem(B.MIN_ROWS, "pfn_consensus", 1)

        def fetch(url):
            if "sticktothemodel" in url:
                raise OSError("down")
            return _pfn_page()

        saved = []
        res = B.run_board_snapshots(
            fetch=fetch, save=lambda s, p: saved.append(s) or len(p["rows"]),
            pause=0)
        assert "sticktothemodel" in res["failed"]
        assert res["ok"]["pfn_consensus"]["rows"] == 3
        assert res["ok"]["pfn_consensus"]["skill_rows"] == 2
        assert saved == ["pfn_consensus"]


def test_implied_pick_prefers_mock_adp():
    assert B.implied_pick({"mock_adp": 12.5, "board_rank": 20}) == 12.5
    assert B.implied_pick({"mock_adp": None, "board_rank": 20}) == 20.0


def test_cron_registers_the_step():
    import ast
    src = open("cron_daily.py").read()
    tree = ast.parse(src)
    steps = next(n.value for n in ast.walk(tree)
                 if isinstance(n, ast.Assign)
                 and getattr(n.targets[0], "id", "") == "CRON_STEPS")
    assert "prospect_board_snapshots" in ast.literal_eval(steps)
    assert '"prospect_board_snapshots", timeout=600' in src
