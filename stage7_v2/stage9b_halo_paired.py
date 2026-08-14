#!/usr/bin/env python3
"""
stage9b_halo_paired.py
======================
Paper 2, Stage 9 addendum.  Is beta_baseline actually different between the
piecewise and additive halo models?

WHY
---
The matched --no-cuts comparison gave

    beta_baseline   piecewise  -0.737 +/- 0.23
                    additive   -0.473 +/- 0.24

and those errors overlap heavily, which invites the conclusion that the two are
indistinguishable.  That conclusion uses the UNPAIRED error, and it is the third
time in this project that the unpaired error has hidden a real effect:

    d(beta) unpaired, arms treated as independent   -0.111 +/- 0.48
    d(beta) paired, same galaxies                   -0.116 +/- 0.027

The same argument applies here.  The two halo runs use the SAME 65 galaxies,
the same data, the same priors and the same declared covariate.  They differ
only in HALO_MODE.  So the per-galaxy difference

    Delta_i = <log10 m22>_additive,i  -  <log10 m22>_piecewise,i

is a paired quantity, and everything common to both models cancels: distance,
inclination, the baryonic decomposition, the soliton scaling.  What survives is
the halo treatment itself.

Regressing Delta_i on the covariate gives the paired estimate of

    beta_baseline(additive) - beta_baseline(piecewise)

which is the number that decides whether the halo model explains part of the
~5/6 of the m22-vs-baryon-dominance drift that the correction map does not.

WHAT IT DOES NOT SHOW
---------------------
This compares two model choices, not a model against truth.  A significant
difference says the drift is halo-sensitive, not that either halo model is
right.  Also, the additive run had median acceptance 0.054 against piecewise's
0.112, so its per-galaxy estimates are noisier; that inflates the residual
scatter and is absorbed by the galaxy bootstrap, which is the conservative
direction.

Usage
-----
  python stage9b_halo_paired.py \
      --cache-a stage8_cache --cache-b stage8_cache_additive \
      --chain-a stage7_v2    --chain-b stage7_additive
"""

from __future__ import annotations

import argparse
import sys
import types

import numpy as np

import stage8_population_inference as S8
import stage8b_paired_shift as S8B


def galaxy_location(rec, use_volume):
    """Volume-corrected location of one galaxy's log10 m22 marginal.

    Uses the same quantile-average (translation) estimator as Stage 8b, which
    was validated there to recover a known shift exactly on a bimodal posterior
    and to flag non-translational cases through the quantile spread.
    """
    m, w = S8B._weights(rec, use_volume)
    return float(np.mean(S8B.wquantile(m, w, S8B.QGRID)))


def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Paired comparison of beta between two halo models.')
    ap.add_argument('--cache-a', default='stage8_cache')
    ap.add_argument('--cache-b', default='stage8_cache_additive')
    ap.add_argument('--chain-a', default='stage7_v2')
    ap.add_argument('--chain-b', default='stage7_additive')
    ap.add_argument('--label-a', default='piecewise')
    ap.add_argument('--label-b', default='additive')
    ap.add_argument('--arm', choices=['baseline', 'corrected', 'both'],
                    default='both')
    ap.add_argument('--no-volume-correction', action='store_true')
    ap.add_argument('--n-boot', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=20260813)
    a = ap.parse_args(argv)
    vol = not a.no_volume_correction
    rng = np.random.default_rng(a.seed)

    A = S8.load_cache(types.SimpleNamespace(cachedir=a.cache_a))
    B = S8.load_cache(types.SimpleNamespace(cachedir=a.cache_b))
    common = sorted(set(A) & set(B))
    print(f'  {a.label_a}: {len(A)} galaxies   {a.label_b}: {len(B)}   '
          f'in common: {len(common)}')
    print(f'  volume correction: {"ON" if vol else "OFF"}')
    if len(common) < 6:
        raise SystemExit('too few galaxies in common')

    arms = (['baseline', 'corrected'] if a.arm == 'both' else [a.arm])
    print('\n' + '=' * 78)
    print('  PAIRED  beta(%s) - beta(%s)' % (a.label_b, a.label_a))
    print('=' * 78)
    print(f'  {"arm":<12}{"n":>4}{"d(beta)":>11}{"68% CI":>21}{"95% CI":>21}')

    store = {}
    for arm in arms:
        x, y = [], []
        for g in common:
            if arm not in A[g] or arm not in B[g]:
                continue
            # Covariate: f_b,core from the piecewise BASELINE arm, so the x-axis
            # is identical to every earlier stage and does not itself depend on
            # the halo model being tested.
            fb = np.asarray(A[g]['baseline']['fb_core'], float)
            fb = fb[np.isfinite(fb)]
            if not fb.size:
                continue
            x.append(float(np.median(fb)))
            y.append(galaxy_location(B[g][arm], vol)
                     - galaxy_location(A[g][arm], vol))
        x, y = np.array(x), np.array(y)
        sl, ci, draws = S8B.boot_slope(x, y, a.n_boot, rng)
        p = 2 * min(float((draws > 0).mean()), float((draws < 0).mean()))
        store[arm] = (sl, ci, p, len(x), y)
        print(f'  {arm:<12}{len(x):>4}{sl:>+11.4f}'
              f'   [{ci[1]:+.4f},{ci[3]:+.4f}]'
              f'   [{ci[0]:+.4f},{ci[4]:+.4f}]')

    print()
    for arm in arms:
        sl, ci, p, n, y = store[arm]
        pstr = (f'p < {1.0/a.n_boot:.1e}' if p == 0 else f'p = {p:.2e}')
        excl = 'EXCLUDES zero' if (ci[0] > 0) == (ci[4] > 0) else 'includes zero'
        print(f'  {arm:<12} 95% CI {excl}, {pstr}')
        print(f'  {"":<12} mean offset {np.mean(y):+.4f} dex, '
              f'scatter {np.std(y):.4f} dex')

    print('\n  UNPAIRED comparison for contrast, if you have both --infer runs:')
    print('    beta_baseline  piecewise -0.737 +/- 0.23,  additive -0.473 +/- 0.24')
    print('    naive difference +0.264 +/- 0.33  -> looks like nothing.')
    print('    The paired number above is the one to believe, for the same')
    print('    reason the paired d(beta) was believed over the unpaired one.')
    print('=' * 78)
    return 0


if __name__ == '__main__':
    sys.exit(main())
