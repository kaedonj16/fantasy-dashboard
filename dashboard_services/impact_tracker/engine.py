"""The Offseason Impact Tracker verdict engine (system v2).

Ported from the validated backtest system
(~/workspace/impact-tracker-backtest/verdict_system.py, run 5 chain plus
the 2026-12-15 fix pass). The chain, exactly as validated:

  Stage 1 Role (representative depth charts) originates; the mover's
  insertion rank in the destination room uses his best share of the
  last three seasons (never for QBs, whose rooms are single-starter),
  so one suppressed season cannot bury a proven top option; Stage 2
  Opportunity Translation (repriced in v2: the projection is built from
  the player's own prior share adjusted by the slot change; the
  destination chair's prior usage only dampens and can never originate
  a Down when the slot improves or holds) confirms under originator
  primacy; path-to-targets originates for WR/TE rookies in its run-3
  form; Stage 3 Situation dampens an Up call only when >= 2 components
  are adverse and none is supportive, and originates a Stock Down in
  the one narrow v2 case (Balanced + dampen condition + bottom-tier
  positional environment index). A low-confidence Stage 1 alone cannot
  move a call off Balanced. QB-change ripples live in qb_change.py
  (validated 8 AGREE / 1 ADJACENT / 0 OPPOSE on Kaedon's labels).

NOT in the chain (validated out, do not re-add): the contract component
and Stage 4 profile/age veto (trashed, run 3), the H1 lean (not
validated, run 4), contract amplify (action ungraded), the individual
lineman measure (cut, run 5), passing-map fit (untested, no coverage).

Calls are directional only: +1 Stock Up, 0 Balanced, -1 Stock Down.
There is no sizing mechanism in the validated system, so no Major
variants are emitted, and no numeric value delta is ever produced.

Data comes from the bundle in data/ (see bundle.py): the same tables
the backtest harness computed from nflverse inputs, so a call made here
is the call the validated system makes. judge_arrival is the arrival
mirror of judge_mover, ported from the v2 label check, where it was
documented and scored as part of the system.

Usage:
  from dashboard_services.impact_tracker.engine import System
  s = System()
  s.judge_mover(gsis, to_team, asof=2026)            # veteran team change
  s.judge_rookie(name, pos, to_team, rnd, asof=2026)  # draft landing
  s.judge_departure(gsis, asof=2026)                 # ripples on the room left behind
  s.judge_arrival(gsis, arrival_share, is_rookie, asof=2026)  # incumbent facing an arrival
  s.judge_qb_change(team, out_gsis, in_gsis=..., asof=2026)   # QB-change ripples
Each returns {call: +1/0/-1, label, subject, evidence: [...], legs: {...}}
(judge_departure returns a list; judge_qb_change returns the mechanism's
per-role dict).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import bundle
from . import qb_change as QM
from . import tendencies as TL

CALLS = {1: "Stock Up", 0: "Balanced", -1: "Stock Down"}


def _sgn(x, t):
    return 1 if x >= t else -1 if x <= -t else 0


class System:
    def __init__(self):
        self.season_agg = bundle.season_agg()
        self.drafts = bundle.drafts()
        self.sa = self.season_agg.set_index(["season", "gsis"])
        self.DC = bundle.depth_charts()
        self.REP = bundle.rep_charts()
        self.ENV = bundle.environment()
        self.CARRY = bundle.carry_profiles()
        self.BAND = {p: float(v) for p, v in bundle.bands().items()}
        self.NOISE = TL.noise_bands()
        self.NAMES = bundle.names()
        self._pct = {}
        self._curves = {}
        # capital priors (rookie outcomes of earlier classes)
        rows = []
        for r in self.drafts.itertuples():
            if r.draft_pos not in ("QB", "RB", "WR", "TE") or pd.isna(r.gsis):
                continue
            row = self._srow(int(r.draft_year), r.gsis)
            if row is None or int(row.games) < 1:
                continue
            rm = self.room(int(r.draft_year), row.team, r.draft_pos)
            slot = next((i + 1 for i, (g, _, _) in enumerate(rm) if g == r.gsis), 99)
            rows.append(dict(cls=int(r.draft_year), pos=r.draft_pos, rnd=int(r.round),
                             opp_share=float(row.opp_share), ppg=float(row.ppg), slot=slot))
        self.rookie_df = pd.DataFrame(rows)

    # ------------------------------------------------------------ helpers
    def display_name(self, gsis, fallback):
        return self.NAMES.get(gsis) or fallback

    def _srow(self, season, gsis):
        try:
            return self.sa.loc[(season, gsis)]
        except KeyError:
            return None

    def room(self, season, team, pos):
        sub = self.season_agg[(self.season_agg.season == season)
                              & (self.season_agg.team == team)
                              & (self.season_agg.pos == pos)].sort_values(
                                  "opp_share", ascending=False)
        return [(r.gsis, float(r.opp_share), float(r.ppg)) for r in sub.itertuples()]

    def chart(self, season, which, team, group):
        return self.DC.get(str(season), {}).get(which, {}).get(team, {}).get(group, [])

    def chart_slot(self, season, which, team, group, gsis):
        lst = self.chart(season, which, team, group)
        return lst.index(gsis) + 1 if gsis in lst else None

    def rep_chart(self, season, team, group):
        """Representative chart (v2): modal-slot order across the season,
        replacing the single final chart for before-state reads."""
        return self.REP.get(str(season), {}).get(team, {}).get(group, [])

    def rep_slot(self, season, team, group, gsis):
        lst = self.rep_chart(season, team, group)
        return lst.index(gsis) + 1 if gsis in lst else None

    def slot_curve(self, season, pos):
        """League-average positional slot-share curve for a season:
        {slot: mean opp_share carried at that slot across team rooms}."""
        key = (season, pos)
        if key not in self._curves:
            per_slot = {}
            teams = sorted({r.team for r in self.season_agg.itertuples()
                            if r.season == season})
            for t in teams:
                for i, (_, sh, _) in enumerate(self.room(season, t, pos)):
                    per_slot.setdefault(i + 1, []).append(sh)
            self._curves[key] = {k: float(np.mean(v)) for k, v in per_slot.items()}
        return self._curves[key]

    def stage2_reprice(self, E, pos, base_share, old_slot, new_slot,
                       proj_slot, new_room, B):
        """v2 Stage 2 for a mover (also mirrored by judge_arrival).
        Returns (s2_delta, s2_sig, text). Projected share = his own
        share x slot-curve ratio; the chair's prior usage dampens
        halfway when smaller; a Down signal cannot originate when the
        slot improves or holds."""
        curve = self.slot_curve(E - 1, pos)
        if old_slot and new_slot and curve.get(old_slot):
            ratio = curve.get(new_slot, curve[old_slot]) / curve[old_slot]
        else:
            ratio = 1.0
        proj_share = base_share * ratio
        chair_share = new_room[proj_slot - 1][1] if proj_slot <= len(new_room) \
            else base_share * 0.5
        dampened = False
        if chair_share < proj_share:
            proj_share = 0.5 * (proj_share + chair_share)
            dampened = True
        s2_delta = proj_share - base_share
        s2_sig = _sgn(s2_delta, B)
        floored = False
        if old_slot and new_slot and new_slot <= old_slot and s2_sig < 0:
            s2_sig = 0
            floored = True
        txt = (f"Stage 2 Translation (repriced): his {base_share:.1f} adjusted by the "
               f"slot change {old_slot} -> {new_slot} (curve ratio {ratio:.2f})"
               + (f", chair {chair_share:.1f} dampens the projection halfway" if dampened else "")
               + f" -> projected {proj_share:.1f} ({s2_delta:+.1f} pts, band {B:.2f})"
               + ("; slot improves or holds, so the chair cannot originate a Down"
                  if floored else ""))
        return s2_delta, s2_sig, txt

    def originate(self, call, dampen, env_index, comps, ev, legs):
        """v2 narrow Situation origination: Balanced + dampen condition +
        bottom-tier positional environment index -> Stock Down."""
        if call == 0 and dampen and env_index is not None and env_index <= 25:
            stack = ", ".join(f"{k} adverse" for k, v in comps.items() if v == -1)
            ev.append(f"Stage 3 Situation ORIGINATION (narrow): positional environment "
                      f"index {env_index:.1f} (bottom tier) with the adverse stack "
                      f"[{stack}] and no supportive component -> Stock Down.")
            legs["situation_originated"] = True
            return -1
        return call

    def env_pct(self, season, metric, team):
        key = (season, metric)
        if key not in self._pct:
            rows = sorted((row[metric], k.split("|")[1]) for k, row in self.ENV.items()
                          if k.startswith(f"{season}|") and row.get(metric) is not None)
            n = len(rows)
            self._pct[key] = {t: (100.0 * i / (n - 1) if n > 1 else 50.0)
                              for i, (_, t) in enumerate(rows)}
        return self._pct[key].get(team)

    def capital_expectation(self, E, pos, rnd):
        prior = self.rookie_df[(self.rookie_df.cls < E) & (self.rookie_df.pos == pos)]
        exact = prior[prior.rnd == rnd]
        if len(exact) >= 8:
            use, basis = exact, f"round {rnd}"
        else:
            day = 1 if rnd == 1 else 2 if rnd <= 3 else 3
            use = prior[prior.rnd.apply(lambda x: 1 if x == 1 else 2 if x <= 3 else 3) == day]
            basis = f"day {day}"
        if len(use) == 0:
            return None
        return dict(exp_share=float(use.opp_share.median()), exp_ppg=float(use.ppg.median()),
                    exp_slot=float(use.slot.median()), basis=basis, n=len(use))

    # ------------------------------------------------------- Stage 3 (I.3)
    def situation(self, E, pos, gsis, is_rookie, to_team, lead_back):
        comps, detail = {}, {}
        env_index = None
        if pos == "RB":
            ps = [self.env_pct(E - 1, m, to_team) for m in ("ppg_rb", "rb_success", "rb_line_yds")]
            if all(p is not None for p in ps):
                idx = float(np.mean(ps))
                env_index = idx
                comps["env"] = -1 if idx <= 25 else 1 if idx >= 75 else 0
                detail["RB environment index (PPG / rush success / line yards percentiles)"] = round(idx, 1)
            pass_ps = [self.env_pct(E - 1, m, to_team) for m in ("pass_att_pg", "pass_epa", "ppg_te")]
            if all(p is not None for p in pass_ps):
                detail["pass environment index (context only for an RB)"] = round(float(np.mean(pass_ps)), 1)
        elif pos in ("WR", "TE"):
            ps = [self.env_pct(E - 1, m, to_team) for m in
                  ("pass_att_pg", "pass_epa", f"ppg_{pos.lower()}")]
            if all(p is not None for p in ps):
                idx = float(np.mean(ps))
                env_index = idx
                comps["env"] = -1 if idx <= 25 else 1 if idx >= 75 else 0
                detail["pass environment index"] = round(idx, 1)
            rb_ps = [self.env_pct(E - 1, m, to_team) for m in ("ppg_rb", "rb_success", "rb_line_yds")]
            if all(p is not None for p in rb_ps):
                detail["RB environment index (context only)"] = round(float(np.mean(rb_ps)), 1)
        if pos == "RB" and not is_rookie and gsis:
            prof = self.CARRY.get(f"{E-1}|{gsis}")
            if prof and prof["n"] >= 40:
                buckets = {b: prof[b] for b in ("interior", "tackle", "end")}
                primary = max(buckets, key=buckets.get)
                if buckets[primary] / max(1, prof["n"]) >= 0.34:
                    ol = bundle.oline_rating(E - 1, to_team)
                    if ol is not None:
                        v = float(ol[f"run_block_{primary}"])
                        comps["gap"] = -1 if v <= 25 else 1 if v >= 75 else 0
                        detail[f"gap O-line ({primary}) percentile"] = round(v, 1)
        if pos in ("RB", "WR", "TE"):
            tp = self.env_pct(E - 1, "trailing_share", to_team)
            if tp is not None:
                comps["script"] = (-1 if tp >= 75 else 1 if tp <= 25 else 0) if pos == "RB" \
                    else (1 if tp >= 75 else -1 if tp <= 25 else 0)
                detail["trailing-share percentile"] = round(tp, 1)
        caller_in = TL.caller(E, to_team)
        caller_prev = TL.caller(E - 1, to_team)
        if caller_in and caller_prev and caller_in != caller_prev \
                and not TL.caller_uncertain(E, to_team):
            tend = {"RB": "committee", "WR": "tgt_wr", "TE": "tgt_te", "QB": "qb_run"}.get(pos)
            if tend and (pos != "RB" or lead_back):
                v, portable = TL.portable_value(caller_in, tend, E)
                a = TL.team_tend(E - 1, to_team, tend)
                band = self.NOISE.get(tend)
                if portable and v is not None and a is not None and band:
                    comps["coach"] = 1 if v - a > band else -1 if a - v > band else 0
                    detail[f"coach tendency ({caller_in}, {tend})"] = \
                        f"portable {v:.3f} vs team {a:.3f} (band {band:.3f})"
        adverse = sum(1 for v in comps.values() if v == -1)
        supportive = sum(1 for v in comps.values() if v == 1)
        return comps, detail, adverse >= 2 and supportive == 0, env_index

    # ------------------------------------------------------------ assembly
    def _assemble(self, s1, lowconf, s2_sig, s2_delta, pure_share, ptt, dampen):
        orig = ptt if ptt is not None else s1
        orig_is_ptt = ptt is not None
        call = 0
        if orig != 0:
            if s2_sig == -orig:
                call = orig if (orig_is_ptt or not lowconf) else 0
            elif (not orig_is_ptt) and lowconf and s2_sig != orig:
                call = 0
            else:
                call = orig
        elif s2_sig != 0 and pure_share:
            call = s2_sig
        if call == 1 and dampen:
            call = 0
        return call

    def _result(self, name, pos, E, call, evidence, legs):
        return dict(subject=name, pos=pos, asof_season=E, call=call,
                    label=CALLS[call], evidence=evidence, legs=legs)

    # ------------------------------------------------------------- events
    def judge_mover(self, gsis, to_team, asof=2026):
        E = asof
        brow = self._srow(E - 1, gsis)
        if brow is None:
            raise ValueError("no prior-season row for subject")
        pos, from_team = brow.pos, brow.team
        name = self.display_name(gsis, brow["name"])
        base_share, base_ppg = float(brow.opp_share), float(brow.ppg)
        B = self.BAND[pos]
        ev = [f"As of the {E} offseason (data through {E-1}): {name} leaves {from_team} for {to_team}."]
        old_room = self.room(E - 1, from_team, pos)
        new_room = self.room(E - 1, to_team, pos)
        base_slot = next((i + 1 for i, (g, _, _) in enumerate(old_room) if g == gsis), None)
        # Insertion rank uses his best share of the last three seasons,
        # not only the latest: a single suppressed season (a new alpha
        # drafted over him, a lost year) must not bury a proven WR1/RB1
        # under the destination room's incumbents. Stage 2 still prices
        # off the latest season's actual share.
        rank_share = base_share
        # QB rooms are single-starter: the chart, not share, orders them,
        # and a QB's share is team pass volume, not depth position.
        for _szn in ((E - 2, E - 3) if pos != "QB" else ()):
            _r = self._srow(_szn, gsis)
            if _r is not None:
                rank_share = max(rank_share, float(_r.opp_share))
        proj_slot = 1 + sum(1 for _, s, _ in new_room if s > rank_share)
        bc = self.rep_slot(E - 1, from_team, pos, gsis)
        # after-state: his slot in the destination's current room (the
        # representative chart) with the event applied (chart order,
        # himself inserted by share order among chart members who have
        # prior-season shares)
        dest_chart = self.rep_chart(E - 1, to_team, pos)
        shares = {g: s for g, s, _ in new_room}
        ordered = sorted([g for g in dest_chart if g in shares] + [gsis],
                         key=lambda g: -(rank_share if g == gsis else shares[g]))
        pc = ordered.index(gsis) + 1 if gsis in ordered else proj_slot
        if bc is not None:
            s1 = 1 if pc < bc else -1 if pc > bc else 0
            lowconf = False
            ev.append(f"Stage 1 Role: representative {E-1} chart {from_team} {pos}{bc} -> projected "
                      f"{to_team} {pos}{pc} in the destination's current room.")
        else:
            s1 = 1 if proj_slot < (base_slot or 99) else -1 if proj_slot > (base_slot or 99) else 0
            lowconf = True
            ev.append(f"Stage 1 Role: {from_team} {pos}{base_slot} -> projected {to_team} "
                      f"{pos}{proj_slot} by prior share [no chart listing; low-confidence].")
        old_slot = bc if bc is not None else base_slot
        new_slot = pc if bc is not None else proj_slot
        s2_delta, s2_sig, s2_txt = self.stage2_reprice(E, pos, base_share, old_slot,
                                                       new_slot, proj_slot, new_room, B)
        ev.append(s2_txt)
        comps, detail, dampen, env_index = self.situation(E, pos, gsis, False, to_team, pc == 1)
        ev.append(f"Stage 3 Situation at {to_team}: " +
                  (", ".join(f"{k} {v:+d}" for k, v in comps.items()) or "no components read") +
                  (f" -> dampens an Up call" if dampen else " -> no dampen") +
                  (f" [{detail}]" if detail else ""))
        legs = dict(stage1=s1, stage1_lowconf=lowconf, stage2_sig=s2_sig,
                    stage2_delta=round(s2_delta, 2), situation=comps,
                    situation_detail=detail, dampen=dampen)
        call = self._assemble(s1, lowconf, s2_sig, s2_delta, proj_slot == base_slot, None, dampen)
        call = self.originate(call, dampen, env_index, comps, ev, legs)
        return self._result(name, pos, E, call, ev, legs)

    def judge_rookie(self, name, pos, to_team, rnd, asof=2026):
        E = asof
        B = self.BAND[pos]
        cap = self.capital_expectation(E, pos, rnd)
        if cap is None:
            raise ValueError("no capital prior")
        ev = [f"As of the {E} draft: {name} ({pos}, round {rnd}) lands with {to_team}."]
        ev.append(f"Capital: round {rnd} expectation {cap['exp_share']:.1f} opportunity, "
                  f"{cap['exp_ppg']:.1f} PPG, typical slot {cap['exp_slot']:.0f} ({cap['basis']}, n={cap['n']}).")
        new_room = self.room(E - 1, to_team, pos)
        proj_slot = 1 + sum(1 for _, s, _ in new_room if s > cap["exp_share"])
        s1 = 1 if proj_slot < cap["exp_slot"] else -1 if proj_slot > cap["exp_slot"] else 0
        ev.append(f"Stage 1 Role: projected {to_team} {pos}{proj_slot} by expected share.")
        if proj_slot <= 2:
            proj_share = cap["exp_share"]
        elif proj_slot == 3:
            proj_share = cap["exp_share"] * 0.6
        else:
            proj_share = cap["exp_share"] * 0.35
        s2_delta = proj_share - cap["exp_share"]
        s2_sig = _sgn(s2_delta, B)
        ev.append(f"Stage 2 Translation: room-adjusted {proj_share:.1f} vs expectation "
                  f"{cap['exp_share']:.1f} ({s2_delta:+.1f} pts).")
        ptt = None
        ptt_txt = None
        if pos in ("WR", "TE"):
            wr_room = self.room(E - 1, to_team, "WR")
            if wr_room:
                a_gsis, a_share, _ = wr_room[0]
                arow = self._srow(E - 1, a_gsis)
                pool = self.season_agg[(self.season_agg.season == E - 1)
                                       & (self.season_agg.pos == "WR")
                                       & (self.season_agg.games >= 6)].sort_values("ppg", ascending=False)
                a_rank = list(pool.gsis).index(a_gsis) + 1 if a_gsis in set(pool.gsis) else 999
                if a_share >= 22 or a_rank <= 24:
                    cs = bundle.contract_state(a_gsis, E)
                    if cs["state"] == "insulated":
                        ptt = -1
                        ptt_txt = (f"Path-to-targets: entrenched alpha {arow['name']} ({a_share:.1f}% share) "
                                   f"is contract-insulated -> Down.")
                    elif cs["commitment"] is not None and cs["commitment"] <= 1 and cs["state"] != "unknown":
                        ptt = 1
                        ptt_txt = (f"Path-to-targets: clearing alpha {arow['name']} ({a_share:.1f}% share) "
                                   f"has {cs['commitment']} season(s) of commitment left -> Up (heir).")
                    else:
                        ptt_txt = (f"Path-to-targets: alpha {arow['name']} ({a_share:.1f}% share), "
                                   f"contract state {cs['state']} -> no PTT call.")
        if ptt_txt:
            ev.append(ptt_txt)
        comps, detail, dampen, env_index = self.situation(E, pos, None, True, to_team, proj_slot == 1)
        ev.append(f"Stage 3 Situation at {to_team}: " +
                  (", ".join(f"{k} {v:+d}" for k, v in comps.items()) or "no components read") +
                  (f" -> dampens an Up call" if dampen else " -> no dampen") +
                  (f" [{detail}]" if detail else ""))
        legs = dict(stage1=s1, stage2_sig=s2_sig, stage2_delta=round(s2_delta, 2),
                    ptt=ptt, situation=comps, situation_detail=detail, dampen=dampen)
        call = self._assemble(s1, True, s2_sig, s2_delta, False, ptt, dampen)
        call = self.originate(call, dampen, env_index, comps, ev, legs)
        return self._result(name, pos, E, call, ev, legs)

    def judge_departure(self, gsis, asof=2026):
        """Ripples on the top-2 remaining players at the departed player's
        position on his team (the Brown -> Smith shape)."""
        E = asof
        drow = self._srow(E - 1, gsis)
        if drow is None:
            raise ValueError("no prior-season row for departed player")
        pos, team = drow.pos, drow.team
        dname = self.display_name(gsis, drow["name"])
        vac_share = float(drow.opp_share)
        B = self.BAND[pos]
        rep_list = self.rep_chart(E - 1, team, pos)
        remaining_chart = [g for g in rep_list if g != gsis]
        room_prev = self.room(E - 1, team, pos)
        remaining_room = [x for x in room_prev if x[0] != gsis]
        out = []
        heirs = []
        for g in remaining_chart:
            if self._srow(E - 1, g) is not None:
                heirs.append(g)
            if len(heirs) == 2:
                break
        for g in heirs:
            srow_ = self._srow(E - 1, g)
            nm = self.display_name(g, srow_["name"])
            bc = rep_list.index(g) + 1
            pc = remaining_chart.index(g) + 1
            order_idx = remaining_room and [x[0] for x in remaining_room].index(g) \
                if g in [x[0] for x in remaining_room] else pc - 1
            inherit = vac_share * (0.5 if order_idx == 0 else 0.3 if order_idx == 1 else 0.15)
            s1 = 1 if pc < bc else -1 if pc > bc else 0
            s2_delta = inherit
            s2_sig = _sgn(s2_delta, B)
            ev = [f"As of the {E} offseason: {dname} leaves {team}, vacating "
                  f"{vac_share:.1f} opportunity points at {pos}.",
                  f"Stage 1 Role: {nm} representative {E-1} chart {pos}{bc} -> {pos}{pc} among the remaining room.",
                  f"Stage 2 Translation: inheritance +{inherit:.1f} pts "
                  f"({'first' if order_idx == 0 else 'second'} in the inheritance order)."]
            comps, detail, dampen, env_index = self.situation(E, pos, g, False, team, pc == 1)
            ev.append(f"Stage 3 Situation at {team}: " +
                      (", ".join(f"{k} {v:+d}" for k, v in comps.items()) or "no components read") +
                      (f" -> dampens an Up call" if dampen else " -> no dampen") +
                      (f" [{detail}]" if detail else ""))
            legs = dict(stage1=s1, stage2_sig=s2_sig,
                        stage2_delta=round(s2_delta, 2), situation=comps,
                        situation_detail=detail, dampen=dampen,
                        vacated_share=round(vac_share, 1))
            call = self._assemble(s1, False, s2_sig, s2_delta, pc == bc, None, dampen)
            call = self.originate(call, dampen, env_index, comps, ev, legs)
            res = self._result(nm, pos, E, call, ev, legs)
            res["gsis"] = g  # metadata for feed composition; not a call input
            out.append(res)
        return out

    def judge_arrival(self, inc_gsis, arr_share, arr_is_rookie, asof=2026):
        """The arrival mirror of judge_mover (v2 label check): an incumbent
        facing an arrival carrying `arr_share` prior opportunity."""
        E = asof
        brow = self._srow(E - 1, inc_gsis)
        if brow is None:
            raise ValueError("no prior-season row for incumbent")
        pos, team = brow.pos, brow.team
        name = self.display_name(inc_gsis, brow["name"])
        base_share = float(brow.opp_share)
        B = self.BAND[pos]
        room_prev = self.room(E - 1, team, pos)
        base_slot = next((i + 1 for i, (g, _, _) in enumerate(room_prev) if g == inc_gsis), None)
        proj_slot = 1 + sum(1 for _, sh, _ in room_prev if sh > base_share) + (1 if arr_share > base_share else 0)
        bc = self.rep_slot(E - 1, team, pos, inc_gsis)
        ev = [f"Arrival (judge_mover v2 math): {name} ({pos}, {team}) faces an arrival "
              f"carrying {arr_share:.1f} prior opportunity."]
        pc = None
        if bc is not None and not arr_is_rookie:
            chart_list = self.rep_chart(E - 1, team, pos)
            shares = {g: sh for g, sh, _ in room_prev}
            members = [(g, shares[g]) for g in chart_list if g in shares]
            ordered = sorted(members + [("__ARR__", arr_share)], key=lambda x: -x[1])
            pc = next(i + 1 for i, (g, _) in enumerate(ordered) if g == inc_gsis)
            s1 = 1 if pc < bc else -1 if pc > bc else 0
            lowconf = False
            ev.append(f"Stage 1 Role: representative {E-1} chart {pos}{bc} -> projected {pos}{pc} with the arrival inserted.")
        else:
            s1 = 1 if proj_slot < (base_slot or 99) else -1 if proj_slot > (base_slot or 99) else 0
            lowconf = True
            ev.append(f"Stage 1 Role: {pos}{base_slot} -> projected {pos}{proj_slot} by prior share "
                      f"[arrival has no chart listing; low-confidence].")
        # slot basis must match on both sides: chart slots when the arrival
        # insertion was read off the chart, usage slots otherwise (the same
        # fallback judge_mover uses when no chart read exists).
        old_slot = bc if pc is not None else base_slot
        new_slot = pc if pc is not None else proj_slot
        s2_delta, s2_sig, s2_txt = self.stage2_reprice(E, pos, base_share, old_slot, new_slot,
                                                       proj_slot, room_prev, B)
        ev.append(s2_txt)
        comps, detail, dampen, env_index = self.situation(E, pos, inc_gsis, False, team, proj_slot == 1)
        ev.append(f"Stage 3 Situation at {team}: " +
                  (", ".join(f"{k} {v:+d}" for k, v in comps.items()) or "no components read") +
                  (f" -> dampens an Up call" if dampen else " -> no dampen") +
                  (f" [{detail}]" if detail else ""))
        legs = dict(stage1=s1, stage1_lowconf=lowconf, stage2_sig=s2_sig,
                    stage2_delta=round(s2_delta, 2), situation=comps,
                    situation_detail=detail, dampen=dampen, replicated="arrival")
        call = self._assemble(s1, lowconf, s2_sig, s2_delta, proj_slot == base_slot, None, dampen)
        call = self.originate(call, dampen, env_index, comps, ev, legs)
        return self._result(name, pos, E, call, ev, legs)

    def judge_qb_change(self, team, out_gsis, in_gsis=None, in_rookie=None,
                        asof=2026, out_relocated=False):
        """QB-change ripples (qb_change.py, validated 8/9 AGREE, 0 OPPOSE
        on Kaedon's QB-change labels). Chart facts (who was QB1) are read
        off the representative charts; an outgoing QB with no chart read
        on this team (an in-season incumbent) is taken as the QB1 the
        event asserts."""
        out_slot = self.rep_slot(asof - 1, team, "QB", out_gsis) if out_gsis else None
        out_was_qb1 = (out_slot == 1) if out_slot is not None else True
        in_was_qb1 = False
        if in_gsis:
            orow = self._srow(asof - 1, in_gsis)
            if orow is not None:
                in_was_qb1 = self.rep_slot(asof - 1, orow.team, "QB", in_gsis) == 1
        return QM.judge_qb_change(team, out_gsis, in_gsis=in_gsis,
                                  in_rookie=in_rookie, asof=asof,
                                  out_relocated=out_relocated,
                                  out_was_qb1=out_was_qb1,
                                  in_was_qb1=in_was_qb1)
