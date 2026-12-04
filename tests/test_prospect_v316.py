"""Tests for prospect model v3.16: the TE gated funnel
discount (V3).

Kaedon approved the build 2026-11-28 ("yeah" to "Build V3
as 3.16?") from the TE philosophy lab
(prospect-runs/te-philosophy-lab-2026-11-28.md). The lab's
question: at TE, should demonstrated funnel production
outweigh traits, efficiency and age for a player who never
owned his room? Its finding: the "he was his team's entire
passing game" fact is priced three times at TE -
production, utilization and breakout, a combined ~.49
nominal weight whose triple voice sits in the blend's mean
term. Collapsing the three legs into one (V1) or capping
their combined weight (V2) flipped the Koziol/Sadiq pair
but blessed busts on the frame gate (Poor 5.1 -> 17.9
under V1; P and S regressed at every V2 dose). The gated
discount (V3) is the form that survived:

At TE, when the PRICED efficiency and the PRICED
competition both sit at or below the frame's 40th
percentile for the leg (55.67 / 78.18, fixed constants
measured on the 2016-2025 frame, never recomputed per
run), the funnel legs' priced values are multiplied by
0.90 - the V-COH55 corroboration idiom as a gate instead
of a cap. Payload legs are unchanged; weights are never
touched; a TE missing either gate leg keeps the funnel
whole.

Lab acceptance at the 10% dose: TE gate .4295/.3721/Poor
5.1 (noise-flat vs 3.15's .4299/.3730/5.1), zero Poor
crossers, Bowers and Fannin Jr. byte-identical, Koziol
79.68 -> 75.94 live with Sadiq untouched at 76.49, and
Jonnu Smith the named honest false positive on the frame
(78.29 -> 75.14).
"""

import pytest

pytest.importorskip("pandas")  # noqa: F401  (keeps CI shard conventions)

import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_building.rookie_pipeline import prospect_model as pm


class TestVersion:
    def test_model_version_is_316(self):
        assert pm.MODEL_VERSION == "3.25"


class TestFunnelGate:
    """The discount reads the priced list _v313_priced_list
    returns: at TE, funnel values x0.90 iff priced
    efficiency <= 55.67 AND priced competition <= 78.18.
    Fixture production values sit at or below the TE
    production stretch's first knot (35.23), where the
    stretch is the identity, so the priced list's other
    shipped transforms do not move the fixture's numbers."""

    # Koziol's shape: elite funnel legs, underneath-volume
    # rates (priced efficiency 33.26) and a soft room
    # (priced competition 49.87).
    LEGS = [("production", 0.2262, 30.0),
            ("utilization", 0.1377, 100.0),
            ("breakout", 0.1409, 94.73),
            ("efficiency", 0.1227, 33.26),
            ("competition", 0.0446, 49.87),
            ("age", 0.1692, 76.0)]

    def _priced(self, legs, pos):
        return {n: v for n, _, v in pm._v313_priced_list(legs, pos, [])}

    def test_constants_are_the_lab_constants(self):
        assert pm.TE_FUNNEL_LEGS == ("production", "utilization",
                                     "breakout")
        assert pm.TE_FUNNEL_GATE_EFFICIENCY_MAX == 55.67
        assert pm.TE_FUNNEL_GATE_COMPETITION_MAX == 78.18
        assert pm.TE_FUNNEL_DISCOUNT == 0.90

    def test_binds_when_both_gate_legs_are_low(self):
        out = self._priced(list(self.LEGS), "TE")
        assert out["production"] == pytest.approx(30.0 * 0.90)
        assert out["utilization"] == pytest.approx(100.0 * 0.90)
        assert out["breakout"] == pytest.approx(94.73 * 0.90)
        # The gate legs and the non-funnel legs are not
        # themselves discounted.
        assert out["efficiency"] == pytest.approx(33.26)
        assert out["competition"] == pytest.approx(49.87)
        assert out["age"] == pytest.approx(76.0)

    def test_sadiq_shape_does_not_bind(self):
        # Sadiq's priced gate legs (74.56 / 90.91): neither
        # is low, so his split-room funnel prices whole.
        legs = [("production", 0.2262, 30.0),
                ("utilization", 0.1377, 44.22),
                ("breakout", 0.1409, 72.43),
                ("efficiency", 0.1227, 74.56),
                ("competition", 0.0446, 90.91)]
        out = self._priced(legs, "TE")
        assert out["production"] == pytest.approx(30.0)
        assert out["utilization"] == pytest.approx(44.22)
        assert out["breakout"] == pytest.approx(72.43)

    def test_bowers_shape_does_not_bind(self):
        # The control's shape: elite efficiency (96.88) and
        # a maxed room (competition 100) - a true
        # funnel-plus-traits profile can never bind.
        legs = [("production", 0.2262, 30.0),
                ("utilization", 0.1377, 100.0),
                ("breakout", 0.1409, 98.0),
                ("efficiency", 0.1227, 96.88),
                ("competition", 0.0446, 100.0)]
        out = self._priced(legs, "TE")
        assert out["production"] == pytest.approx(30.0)
        assert out["utilization"] == pytest.approx(100.0)
        assert out["breakout"] == pytest.approx(98.0)

    def test_gate_needs_both_legs_low(self):
        base = [("production", 0.2262, 30.0),
                ("utilization", 0.1377, 100.0)]
        # Low efficiency alone (real rates, maxed room):
        legs = base + [("efficiency", 0.1227, 33.26),
                       ("competition", 0.0446, 100.0)]
        assert self._priced(legs, "TE")["utilization"] == 100.0
        # Low competition alone (soft room, elite rates):
        legs = base + [("efficiency", 0.1227, 96.88),
                       ("competition", 0.0446, 20.0)]
        assert self._priced(legs, "TE")["utilization"] == 100.0

    def test_boundary_binds_and_just_above_does_not(self):
        base = [("production", 0.2262, 30.0),
                ("utilization", 0.1377, 100.0)]
        at = base + [("efficiency", 0.1227, 55.67),
                     ("competition", 0.0446, 78.18)]
        assert self._priced(at, "TE")["utilization"] == \
            pytest.approx(90.0)
        eff_above = base + [("efficiency", 0.1227, 55.68),
                            ("competition", 0.0446, 78.18)]
        assert self._priced(eff_above, "TE")["utilization"] == 100.0
        comp_above = base + [("efficiency", 0.1227, 55.67),
                             ("competition", 0.0446, 78.19)]
        assert self._priced(comp_above, "TE")["utilization"] == 100.0

    def test_missing_gate_leg_keeps_funnel_whole(self):
        no_comp = [("production", 0.2262, 30.0),
                   ("utilization", 0.1377, 100.0),
                   ("efficiency", 0.1227, 33.26)]
        assert self._priced(no_comp, "TE")["utilization"] == 100.0
        no_eff = [("production", 0.2262, 30.0),
                  ("utilization", 0.1377, 100.0),
                  ("competition", 0.0446, 49.87)]
        assert self._priced(no_eff, "TE")["utilization"] == 100.0

    def test_te_scoped(self):
        # The identical low-gate-leg list at the other
        # positions: no funnel discount anywhere. (QB's
        # production here sits below its V-COH55 cap of
        # efficiency + 55, so the cap does not move it
        # either; the values pass through whole.)
        legs = [("production", 0.2262, 30.0),
                ("utilization", 0.1377, 100.0),
                ("efficiency", 0.1227, 33.26),
                ("competition", 0.0446, 49.87)]
        for pos in ("QB", "RB", "WR"):
            out = self._priced(list(legs), pos)
            assert out["production"] == pytest.approx(30.0), pos
            assert out["utilization"] == pytest.approx(100.0), pos

    def test_weights_untouched(self):
        out = pm._v313_priced_list(list(self.LEGS), "TE", [])
        assert [(n, w) for n, w, _ in out] == \
            [(n, w) for n, w, _ in self.LEGS]


def _gate_frame_path():
    env = os.environ.get("PROSPECT_GATE_FRAME")
    if env and os.path.exists(env):
        return env
    p = os.path.expanduser("~/workspace/prospect-runs/gate_rows_v8.json")
    return p if os.path.exists(p) else None


@pytest.mark.skipif(_gate_frame_path() is None,
                    reason="gate_rows_v8 frame not on disk")
class TestFrameAcceptance:
    """The lab's frame acceptance at 3.16: the anchors and
    the corroborated cohort byte-identical, the named
    false positive and the largest movers at the lab's
    prices, and the payload legs untouched by the
    priced-stage discount."""

    @classmethod
    def setup_class(cls):
        with open(_gate_frame_path()) as f:
            rows = json.load(f)
        cls.scores = {}
        for r in rows:
            if not r.get("_prospect"):
                continue
            sc = pm.score_prospect(copy.deepcopy(r["_prospect"]), None,
                                   skip_sagarin=True)
            cls.scores[f"{r['name']}|{r.get('draft_year')}"] = sc

    def _grade(self, key):
        return self.scores[key]["prospect_score"]

    def test_anchors_byte_identical(self):
        # 3.23 composed re-pin (2026-12-03, rebase onto
        # 3.21): Bowers 96.68 -> 96.42 (the 3.21 B2 dock
        # only) and Burrow 97.51 -> 91.65 (B2-only 97.18;
        # QB-EFF-RUSH-only 91.87; both mechanisms bind -
        # see test_prospect_v314); the other eight anchors
        # are byte-identical. 3.25 re-pin: McCaffrey
        # 96.39 -> 96.45 (the RB utilization re-anchor
        # only; see v314).
        for k, want in [("Brock Bowers|2024", 96.42),
                        ("Kyle Pitts|2021", 95.90),
                        ("Harold Fannin Jr.|2025", 81.63),
                        ("Michael Mayer|2023", 86.52),
                        ("Trey McBride|2022", 77.93),
                        ("Sam LaPorta|2023", 76.30),
                        ("Brevin Jordan|2021", 91.47),
                        ("Christian McCaffrey|2017", 96.45),
                        ("Ja'Marr Chase|2021", 98.27),
                        ("Joe Burrow|2020", 91.65)]:
            assert self._grade(k) == pytest.approx(want, abs=0.01), k

    def test_corroborated_te_cohort_unmoved(self):
        # The 3.15 CAND-1 cohort: none of these binds the
        # funnel gate, so 3.16 leaves every one of them at
        # its 3.15 price.
        for k, want in [("Caleb Wilson|2019", 84.88),
                        ("Hayden Hurst|2018", 55.76),
                        ("Oronde Gadsden II|2025", 91.15),
                        ("Harrison Bryant|2020", 71.21)]:
            assert self._grade(k) == pytest.approx(want, abs=0.01), k

    def test_named_movers_at_lab_prices(self):
        # Jonnu Smith is the shape's honest false positive
        # (FIU file, 354.4 career PPR): the largest producer
        # the discount taxes, and the reason the dose stays
        # at 10%. Cole Turner is the frame's largest mover.
        # 3.21 re-pin: Keenen Brown 62.32 -> 63.04 and
        # Tonyan 51.66 -> 52.67 move UP under the B2 dock
        # (their means sit above their peak sets); Jonnu
        # Smith and Cole Turner do not move.
        for k, want in [("Jonnu Smith|2017", 75.14),
                        ("Cole Turner|2022", 68.57),
                        ("Keenen Brown|2019", 63.04),
                        ("Robert Tonyan|2017", 52.67)]:
            assert self._grade(k) == pytest.approx(want, abs=0.01), k

    def test_payload_legs_are_not_discounted(self):
        # The discount lives in the priced list only:
        # Jonnu's payload production leg still prices his
        # volume whole (69.39, its 3.15 value) while the
        # grade carries the discounted blend.
        sc = self.scores["Jonnu Smith|2017"]
        assert sc["production_score"] == pytest.approx(69.39)
        assert sc["prospect_score"] == pytest.approx(75.14)


@pytest.mark.skipif(_gate_frame_path() is None,
                    reason="gate_rows_v8 frame not on disk")
class TestAttainability6b:
    """Carried from test_prospect_v315.py: top-3 chassis per
    position, every priced leg at the pool p99, must blend
    >= 97.00 at every position under 3.16. (A p99 TE
    chimera's efficiency sits far above the funnel gate,
    so the discount cannot bind it.)"""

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
