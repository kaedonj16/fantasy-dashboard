#!/usr/bin/env python3
"""Verify the 2026-12-03 QB matchup widening against the production
code path.

The variant backtest (workspace:
goals/weekly-start-sit-social-graphics/hidden_files/
backtest_startsit_variants_2026-12-03.py) graded a re-implementation
of the ±5% QB matchup band. This script re-runs its exact method —
same audit spine (W6-W12 Thursday boards), same as-of-Thursday input
reconstruction, same ratio application onto the shipped scores — but
the variant side is produced by calling the production
``utils.start_sit.compute_start_score``, so what is graded is the
code that actually ships, not a port of it.

Expected (report values, pooled W6-W12): QB points Spearman
.210 shipped -> .217 with the wider band; RB/WR/TE unchanged (no
knob shipped at those positions — the RB season-heavy base and the
TE opportunity-share factor from the same 2026 run were cut after
the multi-year backtest showed they do not generalize: RB pooled
2022-2025 .426 -> .420, TE a wash at .265). The QB gain is the one
that repeated across years (pooled 2022-2025 .311 -> .319, up in 3
of 4 seasons), though its tier hit rate did not follow (pooled
.636 -> .630).

PASS = QB beats shipped and lands within 0.01 of .217, and every
other position matches shipped within 0.001 (the ratio step leaves
~1e-15 floating-point residue that can break exact ties in the
shipped scores; any real movement would be far larger).

Data lives outside the repo (the audit + metrics snapshots); override
with STARTSIT_DATA_DIR / PLAYER_METRICS_PATH if they move. Exit 0 on
PASS, 1 on FAIL.
"""
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from utils.start_sit import compute_start_score

DATA_DIR = os.environ.get(
    "STARTSIT_DATA_DIR",
    "/home/hatch/workspace/goals/weekly-start-sit-social-graphics/"
    "hidden_files")
METRICS = os.environ.get(
    "PLAYER_METRICS_PATH",
    "/home/hatch/workspace/trade-intel/metrics/weekly_prep/latest/"
    "player_metrics_2026.json")
BOARDS = {6: 'startsit_scores_w6.json', 7: 'startsit_scores_w7_v4.json',
          8: 'startsit_scores_w8.json', 9: 'startsit_scores_w9.json',
          10: 'startsit_scores_w10.json', 11: 'startsit_scores_w11.json',
          12: 'startsit_board_rows_w12.json'}
WEEKS = [6, 7, 8, 9, 10, 11, 12]
POSITIONS = ['QB', 'RB', 'WR', 'TE']
FORM_SCALES = {'QB': 5.5, 'RB': 4.0, 'WR': 4.0, 'TE': 4.0}
ELITE_FORM_FLOOR_PPG = {'QB': 22.0, 'RB': 20.0, 'WR': 20.0, 'TE': 14.0}
USAGE_SCALES = {'RB': 3.0, 'WR': 2.0, 'TE': 2.0}
FORM_BLEND_WINDOW = 4
EXPECTED_QB = 0.217  # report ratio-variant value

metrics = json.load(open(METRICS))
audit = json.load(open(os.path.join(
    DATA_DIR, 'startsit_tier_accuracy_w6-w12_2026-12-03.json')))

drank_of = {}
for w, f in BOARDS.items():
    d = json.load(open(os.path.join(DATA_DIR, f)))
    for pos, rows_ in d.items():
        if not isinstance(rows_, list):
            continue
        for r in rows_:
            key = (w, pos, str(r.get('pid')) if r.get('pid') else r.get('name'))
            drank_of[key] = r.get('drank')


def played_weeks_before(pid, W):
    p = metrics.get(str(pid))
    if not p:
        return [], None
    out = []
    for wk in sorted((p.get('weeks') or {}).keys(), key=lambda x: int(x)):
        if int(wk) >= W:
            break
        row = p['weeks'][wk]
        if not isinstance(row, dict):
            continue
        if (row.get('gp') or 0) >= 1 or 'off_snp' in row or 'pts_ppr' in row:
            out.append((int(wk), row))
    return out, p


def build_features(pid, pos, W):
    pw, p = played_weeks_before(pid, W)
    f = {'played_games': len(pw), 'season_ppg': 0.0, 'recent_ppg': 0.0,
         'last4_ppg': None, 'last4_games': 0, 'usage_delta': None,
         'snap_trend': None}
    if not pw:
        return f
    pts = [float(r.get('pts_ppr') or 0.0) for _, r in pw]
    f['season_ppg'] = sum(pts) / len(pts)
    f['recent_ppg'] = sum(pts[-3:]) / len(pts[-3:])
    l4 = pts[-4:]
    f['last4_ppg'] = sum(l4) / len(l4)
    f['last4_games'] = len(l4)
    if pos in USAGE_SCALES:
        if pos == 'RB':
            usage = [float(r.get('rush_att') or 0) + float(r.get('rec_tgt') or 0)
                     for _, r in pw]
        else:
            usage = [float(r.get('rec_tgt') or 0) for _, r in pw]
        season_avg = sum(usage) / len(usage)
        f['usage_delta'] = sum(usage[-3:]) / len(usage[-3:]) - season_avg
    shares = []
    for _, r in pw:
        s = r.get('snap_share')
        if s is None and r.get('off_snp') is not None and r.get('tm_off_snp'):
            s = float(r['off_snp']) / float(r['tm_off_snp'])
        if s is not None:
            shares.append(float(s))
    if len(shares) >= 4:
        l4s = shares[-4:]
        f['snap_trend'] = (l4s[2] + l4s[3]) / 2.0 - (l4s[0] + l4s[1]) / 2.0
    return f


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def recon_core(proj, pos, f, drank):
    """The harness's port of the SHIPPED core (the ratio denominator),
    with the matchup at its shipped +/-2% for every position."""
    proj = float(proj or 0)
    played = f['played_games']
    shrink = played / (played + 4.0) if played else 1.0
    season, recent, last4 = f['season_ppg'], f['recent_ppg'], f['last4_ppg']
    base = proj
    if proj > 0 and last4 is not None and last4 > 0:
        window = max(0, min(FORM_BLEND_WINDOW, f['last4_games']))
        if window:
            w = 0.20 * window / FORM_BLEND_WINDOW
            base = (1.0 - w) * proj + w * last4
    form = 1.0
    if recent or season:
        form = 1.0 + clamp((recent - season) / FORM_SCALES[pos], -1.0, 1.0) * 0.08 * shrink
    if form < 1.0 and last4 is not None and last4 >= ELITE_FORM_FLOOR_PPG[pos]:
        form = 1.0
    usage = 1.0
    if f['usage_delta'] is not None and pos in USAGE_SCALES:
        d = f['usage_delta']
        if abs(d) >= 1.0:
            usage = 1.0 + clamp(d / USAGE_SCALES[pos], -1.0, 1.0) * 0.05 * shrink
    form_usage = clamp(form * usage, 0.90, 1.10)
    mu = 1.0
    if drank:
        ease = (32.0 - float(drank)) / 31.0
        mu = (1.0 - 0.04 / 2.0) + ease * 0.04
    rt = 1.0
    if f['snap_trend'] is not None and pos in ('RB', 'WR', 'TE'):
        rt = clamp(1.0 + 0.25 * f['snap_trend'], 0.96, 1.04)
    return base * form_usage * mu * rt


rows = []
for w in WEEKS:
    wk = audit['weeks'][str(w)]
    for pos in POSITIONS:
        for e in wk['positions'][pos]['entries']:
            if e['actual'] is None or e['pid'] is None:
                continue
            drank = drank_of.get((w, pos, str(e['pid'])))
            if drank is None:
                drank = drank_of.get((w, pos, e['name']))
            rows.append({'week': w, 'pos': pos, 'name': e['name'],
                         'pid': str(e['pid']), 'ship': e['score'],
                         'proj': e['proj'], 'actual': e['actual'],
                         'drank': drank,
                         'feat': build_features(e['pid'], pos, w)})

for r in rows:
    f = r['feat']
    rc = recon_core(r['proj'], r['pos'], f, r['drank'])
    new, _, _ = compute_start_score(
        r['proj'],
        recent_ppg=f['recent_ppg'], season_ppg=f['season_ppg'],
        last4_ppg=f['last4_ppg'], last4_games=f['last4_games'],
        played_games=f['played_games'], usage_delta=f['usage_delta'],
        def_rank=r['drank'], def_total=32, position=r['pos'],
        snap_trend=f['snap_trend'])
    r['variant'] = r['ship'] * new / rc if rc and rc > 0 else r['ship']


def ranks_avg(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    r = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(xs, ys):
    if len(xs) < 3:
        return None
    rx, ry = ranks_avg(xs), ranks_avg(ys)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


print(f"{'pos':<4} {'shipped':>8} {'new-code':>9}  halves (ship -> new)")
ok = True
for pos in POSITIONS:
    prs = [r for r in rows if r['pos'] == pos]
    sp_ship = spearman([r['ship'] for r in prs], [r['actual'] for r in prs])
    sp_new = spearman([r['variant'] for r in prs], [r['actual'] for r in prs])
    h = {}
    for label, wks in (('W6-9', {6, 7, 8, 9}), ('W10-12', {10, 11, 12})):
        sel = [r for r in prs if r['week'] in wks]
        h[label] = (spearman([r['ship'] for r in sel], [r['actual'] for r in sel]),
                    spearman([r['variant'] for r in sel], [r['actual'] for r in sel]))
    print(f"{pos:<4} {sp_ship:>8.3f} {sp_new:>9.3f}  "
          f"W6-9 {h['W6-9'][0]:.3f}->{h['W6-9'][1]:.3f}  "
          f"W10-12 {h['W10-12'][0]:.3f}->{h['W10-12'][1]:.3f}")
    if pos == 'QB':
        if not (sp_new > sp_ship and abs(sp_new - EXPECTED_QB) <= 0.01):
            ok = False
            print(f"  FAIL: expected > {sp_ship:.3f} and within 0.01 of {EXPECTED_QB}")
    elif abs(sp_new - sp_ship) > 0.001:
        ok = False
        print(f"  FAIL: {pos} moved but no {pos} knob shipped")
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
