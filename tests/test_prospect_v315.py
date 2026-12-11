"""Tests for prospect model v3.15: the QB corroboration
cap and the tail-scoped percentile shrink.

Kaedon approved the build 2026-11-28 ("go head") from two
labs: the QB lab (prospect-runs/qb-lab-2026-11-27.md,
V-COH55) and the Brevin Jordan TE diagnosis
(prospect-runs/jordan-te-diagnosis-2026-11-27.md, CAND-1).
The build items pinned here:

1. V-COH55: at QB, production's PRICED value caps at the
   priced efficiency value + 55 - the F1-E corroboration
   idiom at the blend stage. The payload leg is unchanged:
   volume may lead, but not 55 points away from the rates
   that are supposed to corroborate it. QB-scoped; a QB
   with no efficiency leg keeps production whole.
2. CAND-1: the F2-A shrink in _pct_reanchor (pools < 200)
   applies only at the percentile tails (pct <= .10 or
   >= .90) - the false-precision case it was written for.
   Mid-pool percentiles price at the full percentile.
3. Attainability acceptance carried from 3.13/3.14 (p99
   chimeras >= 97 at every position, frame-gated).
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import bisect
import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_building.rookie_pipeline import prospect_model as pm


def _qb_season(season=2024, att=420, comp=290, yds=3800, tds=32,
               ints=6, games=13, conf="SEC", team="LSU"):
    return {
        "season": season, "games_played": games, "team": team,
        "conference": conf, "pass_yards": yds, "pass_tds": tds,
        "pass_attempts": att, "completions": comp,
        "interceptions": ints, "rush_attempts": 90,
        "rush_yards": 350, "rush_tds": 5, "receptions": 0,
        "targets": None, "receiving_yards": 0, "receiving_tds": 0,
        "yds_per_carry": None, "yds_per_reception": None,
        "yds_per_attempt": None, "completion_pct": None,
        "td_int_ratio": None, "market_share_yards": None,
        "market_share_tds": None, "team_total_yards": 6500,
        "team_total_tds": 60, "team_pass_rate": 0.58,
        "team_pass_yards": 4600, "team_pass_tds": 46,
        "sagarin_team_rating": None, "dominator_rating": 0.10,
        "depth_rank": 1, "position_group_size": 3,
    }


def _prospect(name, pos, school, seasons):
    return {"name": name, "position": pos, "school": school,
            "player_id": f"TEST_{name.upper().replace(' ', '_')}",
            "seasons": seasons, "athleticism": None}


class TestVersion:
    def test_model_version_is_315(self):
        assert pm.MODEL_VERSION == "3.28"


class TestCoh55:
    """The cap reads the priced list _v313_priced_list
    returns: production min'd at efficiency + 55, QB only,
    weights never touched."""

    def _priced(self, legs, pos):
        return {n: v for n, _, v in pm._v313_priced_list(legs, pos, [])}

    def test_binds_on_a_compiler_gap(self):
        # Robertson's shape: production priced 91.67 against
        # efficiency 26.66 - a 65-point volume/rate gap.
        legs = [("production", 0.24, 91.67),
                ("efficiency", 0.17, 26.66),
                ("age", 0.15, 70.0)]
        out = self._priced(legs, "QB")
        assert out["production"] == pytest.approx(26.66 + 55.0)
        assert out["efficiency"] == pytest.approx(26.66)
        assert out["age"] == pytest.approx(70.0)

    def test_does_not_bind_within_the_gap(self):
        legs = [("production", 0.24, 80.0),
                ("efficiency", 0.17, 30.0)]
        assert self._priced(legs, "QB")["production"] == 80.0

    def test_exactly_at_the_cap_is_unchanged(self):
        legs = [("production", 0.24, 85.0),
                ("efficiency", 0.17, 30.0)]
        assert self._priced(legs, "QB")["production"] == 85.0

    def test_no_efficiency_leg_keeps_production_whole(self):
        legs = [("production", 0.24, 95.0), ("age", 0.15, 70.0)]
        assert self._priced(legs, "QB")["production"] == 95.0

    def test_qb_scoped(self):
        legs = [("production", 0.24, 91.67),
                ("efficiency", 0.17, 26.66)]
        # RB/WR run no production transform: the value
        # passes through whole, far above efficiency + 55.
        for pos in ("RB", "WR"):
            assert self._priced(list(legs), pos)["production"] == 91.67
        # TE runs its own shipped transform (the Phase 3-TE
        # production stretch): the value is the stretch's,
        # not the corroboration cap's 81.66.
        te = self._priced(list(legs), "TE")["production"]
        assert te == pytest.approx(pm._thin_top_map(
            91.67, pm.TE_PROD_STRETCH2_KNOTS, (97.0, 99.0)))
        assert te != pytest.approx(26.66 + 55.0)

    def test_weights_untouched(self):
        legs = [("production", 0.24, 91.67),
                ("efficiency", 0.17, 26.66)]
        out = pm._v313_priced_list(list(legs), "QB", [])
        assert [(n, w) for n, w, _ in out] == [("production", 0.24),
                                               ("efficiency", 0.17)]

    def test_payload_leg_is_not_capped(self):
        # A compiler fixture: enormous volume, poor rates.
        # The payload production leg prices the volume whole
        # (100.0); the blend consumes it capped at the priced
        # efficiency + 55.
        p = _prospect("Compiler Qb", "QB", "Baylor", [
            _qb_season(2023, att=640, comp=320, yds=4900, tds=38,
                       ints=24, conf="Big 12", team="Baylor"),
            _qb_season(2024, att=660, comp=330, yds=5100, tds=41,
                       ints=26, conf="Big 12", team="Baylor")])
        captured = {}
        orig = pm._blend_grade

        def wrap(priced, pos=None, allow_peak=True, trim_block=(), **kw):
            captured["priced"] = {n: v for n, _, v in priced}
            return orig(priced, pos, allow_peak=allow_peak,
                        trim_block=trim_block, **kw)

        pm._blend_grade = wrap
        try:
            out = pm.score_prospect(copy.deepcopy(p), None,
                                    skip_sagarin=True)
        finally:
            pm._blend_grade = orig
        assert out["production_score"] == pytest.approx(100.0)
        assert captured["priced"]["production"] == pytest.approx(
            captured["priced"]["efficiency"] + 55.0)
        assert captured["priced"]["production"] < out["production_score"]


class TestTailScopedShrink:
    """_pct_reanchor on the TE pool (n = 103 < 200): the
    shrink survives only where the percentile is a tail
    estimate; mid-pool prices the full percentile."""

    POOL = pm.TE_ATH_POOL

    def _expect_full(self, value):
        pct = bisect.bisect_right(self.POOL, float(value)) / len(self.POOL)
        return 5.0 + 95.0 * pct

    def _expect_shrunk(self, value):
        n = len(self.POOL)
        k = n / (n + 100.0)
        return float(value) + (self._expect_full(value) - float(value)) * k

    def test_pool_facts(self):
        assert len(self.POOL) == 103 and len(self.POOL) < 200

    def test_mid_pool_prices_full_percentile(self):
        mid = self.POOL[51]
        pct = bisect.bisect_right(self.POOL, mid) / len(self.POOL)
        assert 0.10 < pct < 0.90
        assert pm._pct_reanchor(self.POOL, mid) == pytest.approx(
            self._expect_full(mid))

    def test_just_inside_mid_pool_is_unshrunk(self):
        # bisect_right of the 11th body gives pct 11/103,
        # the first rank past the .10 tail line.
        v = self.POOL[10]
        pct = bisect.bisect_right(self.POOL, v) / len(self.POOL)
        assert 0.10 < pct < 0.90
        assert pm._pct_reanchor(self.POOL, v) == pytest.approx(
            self._expect_full(v))

    def test_low_tail_still_shrinks(self):
        # pct 10/103 <= .10: the tail estimate F2 was
        # written for keeps its shrink.
        v = self.POOL[9]
        pct = bisect.bisect_right(self.POOL, v) / len(self.POOL)
        assert pct <= 0.10
        assert pm._pct_reanchor(self.POOL, v) == pytest.approx(
            self._expect_shrunk(v))

    def test_high_tail_still_shrinks(self):
        top = self.POOL[-1]
        assert pm._pct_reanchor(self.POOL, top) == pytest.approx(
            self._expect_shrunk(top))
        shrunk = pm._pct_reanchor(self.POOL, top)
        assert top < shrunk < 100.0

    def test_large_pool_untouched(self):
        # WR athleticism pool (239 >= 200) prices at the full
        # percentile, byte-identical to 3.13/3.14.
        top = pm.WR_ATH_POOL[-1]
        assert pm._pct_reanchor(pm.WR_ATH_POOL, top) == 100.0
        mid = pm.WR_ATH_POOL[120]
        assert pm._pct_reanchor(pm.WR_ATH_POOL, mid) == pytest.approx(
            5.0 + 95.0 * (bisect.bisect_right(
                pm.WR_ATH_POOL, mid) / len(pm.WR_ATH_POOL)))


def _gate_frame_path():
    env = os.environ.get("PROSPECT_GATE_FRAME")
    if env and os.path.exists(env):
        return env
    p = os.path.expanduser("~/workspace/prospect-runs/gate_rows_v8.json")
    return p if os.path.exists(p) else None


@pytest.mark.skipif(_gate_frame_path() is None,
                    reason="gate_rows_v8 frame not on disk")
class TestFrameAcceptance:
    """The labs' frame acceptance at 3.15: the five anchors
    byte-identical, COH55's two movers and controls, and
    CAND-1's TE cohort at the Jordan lab's prices."""

    @classmethod
    def setup_class(cls):
        with open(_gate_frame_path()) as f:
            rows = json.load(f)
        cls.grades = {}
        for r in rows:
            if not r.get("_prospect"):
                continue
            sc = pm.score_prospect(copy.deepcopy(r["_prospect"]), None,
                                   skip_sagarin=True)
            cls.grades[f"{r['name']}|{r.get('draft_year')}"] = \
                sc["prospect_score"]

    def test_anchors_byte_identical(self):
        # 3.23 composed re-pin (2026-12-03, rebase onto
        # 3.21): Bowers 96.68 -> 96.42, Burrow 97.51 ->
        # 91.65 (both mechanisms bind; see
        # test_prospect_v314 for the same re-pin).
        # 3.25 re-pin: McCaffrey 96.39 -> 96.45 (the RB
        # utilization re-anchor only; see v314).
        for k, want in [("Brock Bowers|2024", 96.42),
                        ("Kyle Pitts|2021", 95.90),
                        ("Christian McCaffrey|2017", 96.45),
                        ("Ja'Marr Chase|2021", 98.27),
                        ("Joe Burrow|2020", 91.65)]:
            assert self.grades[k] == pytest.approx(want, abs=0.01), k

    def test_coh55_movers_and_controls(self):
        # The only two frame QBs the cap moves >= 2: both
        # zero-outcome compilers. The controls (Burrow is in
        # the anchor test) do not move at all.
        # 3.23 composed re-pin (2026-12-03, rebase onto
        # 3.21): both mechanisms bind on all five files
        # (every one carries 2+ unpriced legs on the frame
        # basis, and every one has a career rushing read);
        # single-mechanism values in parentheses (B2-only /
        # QB-EFF-RUSH-only), composed values rescored here:
        # Webb 69.71 (69.04 / 70.38 - the two cancel),
        # Fitzgerald 54.26 -> 60.86 (50.50 / 63.13),
        # Nix 96.44 -> 93.89 (96.01 / 94.28), Mac Jones
        # 91.84 -> 89.26 (91.48 / 89.58), Allen 45.73 ->
        # 45.55 (45.27 / 45.99). The COH55 cap deltas this
        # test was written for are unchanged underneath.
        # 3.28 re-pin (2026-12-11, ablation-verified
        # against the shipped code): Webb 69.71 -> 67.72
        # and Fitzgerald 60.86 -> 59.65 on the production
        # x efficiency interaction alone (efficiency 23.92
        # / 34.8; the declare credit does not bind on
        # either file); Nix 93.89 unchanged (neither
        # mechanism binds: efficiency 94.33, five counting
        # seasons); Mac Jones 91.84-lineage pin 89.26 ->
        # 88.91 - the declare credit binds on his age leg
        # (+3.00, 74.77 -> 77.77) but the composed grade
        # moves -0.35 through the blend's peak/trim on his
        # leg set, and the interaction does not bind
        # (efficiency 92.86); Allen 45.55 -> 46.16 with
        # both binding (declare +0.72, interaction -0.11).
        # The COH55 cap deltas this test was written for
        # are unchanged underneath.
        for k, want in [("Davis Webb|2017", 67.72),
                        ("Nick Fitzgerald|2019", 59.65),
                        ("Bo Nix|2024", 93.89),
                        ("Mac Jones|2021", 88.91),
                        ("Josh Allen|2018", 46.16)]:
            assert self.grades[k] == pytest.approx(want, abs=0.01), k

    def test_cand1_te_cohort(self):
        for k, want in [("Brevin Jordan|2021", 91.47),
                        ("Trey McBride|2022", 77.93),
                        ("Harold Fannin Jr.|2025", 81.63),
                        ("Michael Mayer|2023", 86.52),
                        ("Caleb Wilson|2019", 84.88),
                        ("Hayden Hurst|2018", 55.76),
                        ("Oronde Gadsden II|2025", 91.15),
                        ("Harrison Bryant|2020", 71.21),
                        ("Sam LaPorta|2023", 76.30)]:
            assert self.grades[k] == pytest.approx(want, abs=0.01), k


@pytest.mark.skipif(_gate_frame_path() is None,
                    reason="gate_rows_v8 frame not on disk")
class TestAttainability6b:
    """Carried from test_prospect_v314.py: top-3 chassis per
    position, every priced leg at the pool p99, must blend
    >= 97.00 at every position under 3.15."""

    def test_p99_chimeras_clear_97_everywhere(self):
        import numpy as np

        with open(_gate_frame_path()) as f:
            rows = json.load(f)
        captured = {}
        holder = [None]
        orig = pm._blend_grade

        def wrap(priced, pos=None, allow_peak=True, trim_block=(), **kw):
            captured[holder[0]] = (list(priced), allow_peak,
                                   tuple(trim_block))
            return orig(priced, pos, allow_peak=allow_peak,
                        trim_block=trim_block, **kw)

        pm._blend_grade = wrap
        try:
            scored = {}
            for r in rows:
                if not r.get("_prospect"):
                    continue
                holder[0] = r["name"]
                p = r["_prospect"]
                eff = pm._college_position_for(p) or r["position"]
                sc = pm.score_prospect(copy.deepcopy(p), None,
                                       skip_sagarin=True)
                scored[r["name"]] = {
                    "grade": sc["prospect_score"], "pos": eff,
                    "cap": captured.get(r["name"]),
                    "payload_ath": sc.get("athleticism_score")}
        finally:
            pm._blend_grade = orig

        moved = [r["name"] for r in rows if r.get("_prospect")
                 and pm._college_position_for(r["_prospect"])
                 and pm._college_position_for(r["_prospect"])
                 != r["position"]]
        assert moved == ["Thomas Duarte"]

        for pos in ("QB", "RB", "WR", "TE"):
            pool = {nm: d for nm, d in scored.items()
                    if d["pos"] == pos}
            dist = {}
            for d in pool.values():
                if not d["cap"]:
                    continue
                for (ln, _, v) in d["cap"][0]:
                    if ln == "athleticism" and pos == "RB" \
                            and d["payload_ath"] is None:
                        continue
                    dist.setdefault(ln, []).append(v)
            dist = {k: sorted(v) for k, v in dist.items()}
            best = 0.0
            for nm, _ in sorted(pool.items(),
                                key=lambda kv: -kv[1]["grade"])[:3]:
                priced, ap, tb = pool[nm]["cap"]
                syn = [(ln, w, float(np.percentile(dist[ln], 99))
                        if ln in dist else v)
                       for (ln, w, v) in priced]
                best = max(best, pm._blend_grade(
                    syn, pos, allow_peak=ap, trim_block=tb))
            assert best >= 97.00, f"{pos} chimera {best:.2f} < 97"
