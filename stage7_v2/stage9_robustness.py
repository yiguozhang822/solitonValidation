#!/usr/bin/env python3
"""
stage9_robustness.py
====================
Paper 2, Stage 9.  Robustness sweep on the Stage 8b headline

    d(beta) = -0.1163,  95% CI [-0.1742, -0.0712]

WHAT IS AND IS NOT WORTH TESTING
--------------------------------
d(beta) is a PAIRED quantity: it is the difference between two arms fitted to
the same galaxies with the same data, priors and initialization.  Anything that
shifts both arms the same way cancels.  That is why the paired error is 0.027
against the unpaired 0.48, and it is also why the expensive robustness
variations are the LEAST likely to move the answer.  Ordering the sweep by cost
rather than by tradition:

  PHASE 1  free, seconds, no chains re-read.  Everything here runs off the
           existing stage8_cache.  Selection cuts, jackknife and influence,
           covariate choice, volume correction, estimator choice.  This is the
           bulk of the robustness table and it is what this script does.

  PHASE 2  cheap, one re-extract (~30 min of I/O, no MCMC).  Prior variations
           by importance reweighting: a change of prior is exactly a change of
           per-sample weight, provided the new prior's support lies inside the
           old one.  Needs the nuisance parameters (Yd, Yb, alpha, log10_rn,
           inc) added to the cache, which the Stage 8 extractor currently drops.
           Not implemented here; see the note at the bottom of the output.

  PHASE 3  expensive, ~6 h of MCMC per variant.  HALO_MODE piecewise vs
           additive, INNER_EXTRAP powerlaw vs solid_body.  Run at most one or
           two, and only after Phase 1 shows what is actually fragile.

THE TWO OPEN CAVEATS FROM STAGE 8b, BOTH ADDRESSED HERE
-------------------------------------------------------
  * The bootstrap p-value was reported as 0.  It cannot be: a percentile
    bootstrap bounds p at 1/n_boot.  Reported here as an inequality.
  * Dropping the three largest-magnitude shifts moved the median-based slope
    from -0.114 to -0.080, a 30% change that was never followed up.  The
    jackknife and leave-k-out sections below quantify that properly.

Usage
-----
  python stage9_robustness.py --chaindir stage7_v2 --cachedir stage8_cache
"""

from __future__ import annotations

import argparse
import glob
import json
import sys

import numpy as np

import stage8_population_inference as S8
import stage8b_paired_shift as S8B

ARMS = S8.ARMS

# The four thresholds declared before the Stage 7 full table was seen.
DECLARED = dict(chi2=3.0, nu=5, wall=0.5, conv='tau5')


# =====================================================================
# SECTION 1.  BUILD THE PER-GALAXY TABLE ONCE
# =====================================================================

def build_table(a):
    data = S8.load_cache(a)
    if not data:
        raise SystemExit(f'no cached chains in {a.cachedir}; '
                         f'run stage8_population_inference.py --extract')
    meta = {}
    for jf in sorted(glob.glob(f'{a.chaindir}/summary_*.json')):
        with open(jf) as fh:
            S = json.load(fh)
        if S.get('status') == 'ok':
            meta.setdefault(S['galaxy'], {})[S['arm']] = S

    rows = []
    for g in sorted(data):
        if g not in meta or set(meta[g]) != set(ARMS):
            continue
        M = meta[g]
        r = dict(g=g,
                 nu=M['corrected']['nu'],
                 chi2r=max(M[k]['chi2_red_at_map'] for k in ARMS),
                 wall=max(M[k].get('fb_frac_above_0p7', 0.0) for k in ARMS),
                 tau5=all(M[k].get('tau_pass_5') and M[k].get('acc_ok')
                          for k in ARMS),
                 tau50=all(M[k].get('tau_pass_50') and M[k].get('acc_ok')
                           for k in ARMS),
                 mf=min(M[k].get('rc0_mode_frac', np.nan) for k in ARMS))
        for vol in (True, False):
            s = S8B.shifts_for_galaxy(data[g]['corrected'],
                                      data[g]['baseline'], vol)
            for kk, vv in s.items():
                r[f'{kk}_vol' if vol else f'{kk}_novol'] = vv
        fb = np.asarray(data[g]['baseline']['fb_core'], float)
        r['x_fb'] = float(np.median(fb[np.isfinite(fb)]))
        fr = np.asarray(data[g]['corrected']['f_r'], float)
        fr = fr[np.isfinite(fr) & (fr > 0)]
        r['x_logfr'] = float(np.log10(np.median(fr)))
        rows.append(r)
    return rows


def select(rows, chi2=3.0, nu=5, wall=0.5, conv='tau5'):
    out = []
    for r in rows:
        if r['chi2r'] >= chi2 or r['nu'] < nu or r['wall'] >= wall:
            continue
        if conv and not r[conv]:
            continue
        out.append(r)
    return out


def fit(rows, est='qshift', cov='x_fb', vol=True, n_boot=20000, rng=None):
    key = f'{est}_vol' if vol else f'{est}_novol'
    x = np.array([r[cov] for r in rows], float)
    y = np.array([r[key] for r in rows], float)
    if len(x) < 5 or x.std() < 1e-12:
        return None
    rng = rng or np.random.default_rng(0)
    sl, ci, draws = S8B.boot_slope(x, y, n_boot, rng)
    p = 2 * min(float((draws > 0).mean()), float((draws < 0).mean()))
    return dict(n=len(x), slope=sl, ci=ci, p=p, n_boot=len(draws))


def show(lab, f, ref=None):
    if f is None:
        print(f'  {lab:<34}   too few galaxies')
        return
    d = '' if ref is None else f'{f["slope"]-ref:+8.4f}'
    print(f'  {lab:<34}{f["n"]:>4}{f["slope"]:>+10.4f}'
          f'   [{f["ci"][1]:+.4f},{f["ci"][3]:+.4f}]'
          f'   [{f["ci"][0]:+.4f},{f["ci"][4]:+.4f}]{d:>9}')


# =====================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description='Stage 9 robustness sweep.')
    ap.add_argument('--chaindir', default='stage7_v2')
    ap.add_argument('--cachedir', default='stage8_cache')
    ap.add_argument('--n-boot', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=20260812)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)

    rows = build_table(a)
    base_rows = select(rows, **DECLARED)
    print(f'  galaxies with both arms cached: {len(rows)}')
    print(f'  declared-cut sample:            {len(base_rows)}')

    ref = fit(base_rows, n_boot=a.n_boot, rng=rng)
    if ref is None:
        raise SystemExit(
            f'the declared-cut sample has only {len(base_rows)} galaxies, too '
            f'few to fit.\n  Check that --chaindir points at the Stage 7 '
            f'summaries and --cachedir at the Stage 8 cache.')
    print('\n' + '=' * 86)
    print('  STAGE 9 ROBUSTNESS SWEEP on d(beta)'.center(86))
    print('=' * 86)
    print(f'  {"variant":<34}{"n":>4}{"slope":>10}{"68% CI":>21}'
          f'{"95% CI":>21}{"shift":>9}')
    show('DECLARED CUTS (reference)', ref)

    # ---- 1. selection cuts, one at a time -----------------------------
    print('\n  --- selection cuts, varied one at a time ---')
    for v in (2.0, 5.0, 1e9):
        d = dict(DECLARED, chi2=v)
        show(f'chi2/nu < {v:g}', fit(select(rows, **d), n_boot=a.n_boot,
                                     rng=rng), ref['slope'])
    for v in (0, 8, 12):
        d = dict(DECLARED, nu=v)
        show(f'nu >= {v}', fit(select(rows, **d), n_boot=a.n_boot, rng=rng),
             ref['slope'])
    for v in (0.3, 0.7, 1.01):
        d = dict(DECLARED, wall=v)
        show(f'fb wall frac < {v:g}', fit(select(rows, **d), n_boot=a.n_boot,
                                          rng=rng), ref['slope'])
    for v, lab in [('tau50', 'emcee 50-tau (strict)'), (None, 'no convergence cut')]:
        d = dict(DECLARED, conv=v)
        show(lab, fit(select(rows, **d), n_boot=a.n_boot, rng=rng), ref['slope'])
    show('NO CUTS AT ALL', fit(select(rows, chi2=1e9, nu=0, wall=1.01,
                                      conv=None), n_boot=a.n_boot, rng=rng),
         ref['slope'])

    # ---- 2. analysis choices ------------------------------------------
    print('\n  --- analysis choices ---')
    for est in ('median', 'mean', 'mode'):
        show(f'estimator = {est}', fit(base_rows, est=est, n_boot=a.n_boot,
                                       rng=rng), ref['slope'])
    show('covariate = log10 f_r', fit(base_rows, cov='x_logfr',
                                      n_boot=a.n_boot, rng=rng), ref['slope'])
    show('volume correction OFF', fit(base_rows, vol=False, n_boot=a.n_boot,
                                      rng=rng), ref['slope'])
    show('unimodal only (mf>0.9)',
         fit([r for r in base_rows if r['mf'] > 0.9], n_boot=a.n_boot, rng=rng),
         ref['slope'])
    show('multimodal only (mf<=0.9)',
         fit([r for r in base_rows if r['mf'] <= 0.9], n_boot=a.n_boot, rng=rng),
         ref['slope'])

    # ---- 3. influence: the caveat left open in Stage 8b ---------------
    print('\n  --- influence (Stage 8b left this open) ---')
    x = np.array([r['x_fb'] for r in base_rows])
    y = np.array([r['qshift_vol'] for r in base_rows])
    n = len(x)
    if n < 6:
        print('  too few galaxies for a jackknife')
        return 0
    full = ref['slope']
    loo = np.empty(n)
    for i in range(n):
        m = np.ones(n, bool)
        m[i] = False
        A = np.vstack([np.ones(n - 1), x[m] - x[m].mean()]).T
        loo[i] = np.linalg.lstsq(A, y[m], rcond=None)[0][1]
    # Jackknife standard error, the classic estimator.
    jack_se = np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2))
    infl = loo - full
    order = np.argsort(-np.abs(infl))
    print(f'  full-sample slope {full:+.4f}, jackknife SE {jack_se:.4f}'
          f'  -> {abs(full)/jack_se:.1f} jackknife sigma')
    print(f'  leave-one-out range [{loo.min():+.4f}, {loo.max():+.4f}]'
          f'   all same sign: {bool(np.all(loo < 0) or np.all(loo > 0))}')
    print('  most influential galaxies:')
    for i in order[:5]:
        print(f'      {base_rows[i]["g"]:<12} slope without it {loo[i]:+.4f}'
              f'   change {infl[i]:+.4f}   x={x[i]:.3f}  shift={y[i]:+.4f}')

    # leave-k-out worst case: the honest version of "drop the 3 biggest"
    for k in (2, 3, 5):
        worst = None
        idx = np.argsort(-np.abs(y - y.mean()))[:8]   # candidates only
        from itertools import combinations
        for c in combinations(idx, k):
            m = np.ones(n, bool)
            m[list(c)] = False
            if x[m].std() < 1e-12:
                continue
            A = np.vstack([np.ones(m.sum()), x[m] - x[m].mean()]).T
            s = np.linalg.lstsq(A, y[m], rcond=None)[0][1]
            if worst is None or abs(s) < abs(worst[0]):
                worst = (s, c)
        if worst:
            names = [base_rows[i]['g'] for i in worst[1]]
            print(f'  worst-case leave-{k}-out: slope {worst[0]:+.4f} '
                  f'(removing {names})')

    # ---- 4. verdict ----------------------------------------------------
    print('\n' + '=' * 86)
    nb = ref['n_boot']
    pstr = (f'p < {1.0/nb:.1e} (bounded by n_boot, NOT zero)'
            if ref['p'] == 0 else f'p = {ref["p"]:.2e}')
    print(f'  reference d(beta) = {ref["slope"]:+.4f}'
          f'  95% CI [{ref["ci"][0]:+.4f},{ref["ci"][4]:+.4f}]   {pstr}')
    print('  Report the interval, not a sigma count: a percentile bootstrap on'
          '\n  29 galaxies cannot resolve tail probabilities far from the body.')
    print('\n  NOT COVERED HERE, and needing separate runs:')
    print('    Phase 2 (cheap, one re-extract, no MCMC): prior variations by')
    print('      importance reweighting. Requires Yd, Yb, alpha, log10_rn and')
    print('      inc in the cache; the Stage 8 extractor drops them.')
    print('    Phase 3 (~6 h each): HALO_MODE additive, INNER_EXTRAP')
    print('      solid_body. Both shift the arms together, so d(beta) should')
    print('      be largely insensitive; that is a prediction worth testing')
    print('      once, not a reason to skip it silently.')
    print('=' * 86)
    return 0


if __name__ == '__main__':
    sys.exit(main())
