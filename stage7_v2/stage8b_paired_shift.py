#!/usr/bin/env python3
"""
stage8b_paired_shift.py
=======================
Paper 2, Stage 8 addendum.  The paired estimate of how much the correction map
shifts the m22-vs-baryon-dominance trend.

WHY THIS EXISTS
---------------
stage8_population_inference.py fits the two arms SEPARATELY and then differences
their beta posteriors as if they were independent.  They are not: the two arms
use the same galaxies, the same data, the same priors and the same
initialization, and differ only by apply_correction.  Differencing them as
independent inflates the error enormously.  On the 29-galaxy sample it gave

    beta_corrected - beta_baseline = -0.111  +/- 0.48        (unpaired)

while the paired data give the same central value with a thirtieth of the width.
The unpaired number is not wrong, it is just far too coarse to see the effect,
and reading it as "no effect" would be a mistake.

WHAT IS AND IS NOT RECOVERABLE
------------------------------
The two arms were sampled in separate MCMC runs, so the chains are NOT paired
sample-by-sample and the exact posterior correlation between arms cannot be
reconstructed from what is on disk.  What can be done, and what this script
does, is estimate a per-galaxy SHIFT

    Delta_i = <log10 m22>_corrected  -  <log10 m22>_baseline

and then fit

    Delta_i  =  a  +  b * (x_i - xbar)  +  scatter

The regression error on b is estimated by bootstrap over GALAXIES, so it
absorbs whatever the per-galaxy shift uncertainty happens to be, without
needing to know it: any error in Delta_i shows up as residual scatter and is
carried into the bootstrap.  b is the paired estimate of
beta_corrected - beta_baseline.

THE MULTIMODALITY PROBLEM, AND THE FIX
--------------------------------------
14 of the 29 kept galaxies have rc0_mode_frac <= 0.9.  A difference of marginal
MEDIANS is a poor point estimate when the posterior has several modes, because
the median can jump between modes for reasons unrelated to the correction.
Four estimators are therefore computed and compared:

  median    difference of (volume-corrected) marginal medians.  The Stage 7
            preview quantity.  Included so the comparison is like-for-like.
  mean      difference of volume-corrected marginal means.
  qshift    the TRANSLATION estimator: mean over quantiles of
            Q_corrected(q) - Q_baseline(q).  If the correction approximately
            translates the posterior, every quantile moves by the same amount,
            so this averages over the whole distribution instead of trusting
            one point of it.  Robust to multimodality as long as the SHAPE is
            preserved, and the spread of the per-quantile differences measures
            how badly that assumption fails.
  mode      difference of the dominant-mode locations, found by taking the
            highest-density region of each arm's marginal.

If all four agree, the shift is not an artifact of how the posterior was
summarised.  If they disagree, the qshift spread says why.

Every estimator applies the ln_W_msol volume weight first, for the reason
documented in stage8_population_inference.py: Stage 7 ran without
--normalize-msol-prior, so the marginal prior on log10 m22 is not flat.

Usage
-----
  python stage8b_paired_shift.py --chaindir stage7_v2 --cachedir stage8_cache
"""

from __future__ import annotations

import argparse
import sys
import types

import numpy as np

import stage8_population_inference as S8


# =====================================================================
# SECTION 1.  WEIGHTED SUMMARIES OF ONE MARGINAL
# =====================================================================

def _weights(rec, use_volume):
    m = np.asarray(rec['log10_m22'], float)
    lnV = np.asarray(rec.get('ln_W_msol', np.zeros_like(m)), float)
    good = np.isfinite(m) & np.isfinite(lnV)
    m, lnV = m[good], lnV[good]
    if use_volume:
        lw = -lnV
        lw -= lw.max()
        w = np.exp(lw)
    else:
        w = np.ones_like(m)
    return m, w / w.sum()


def wquantile(m, w, q):
    """Weighted quantiles.  q may be an array."""
    o = np.argsort(m)
    m, w = m[o], w[o]
    c = np.cumsum(w) - 0.5 * w
    return np.interp(np.atleast_1d(q), c, m)


def wmode(m, w, frac=0.25, nbin=200):
    """Location of the highest-density region holding `frac` of the weight.

    Deliberately not a histogram peak: on a multimodal marginal the tallest
    single bin is noisy, whereas the densest interval containing a quarter of
    the mass is stable and still picks the dominant mode.
    """
    lo, hi = m.min(), m.max()
    if hi <= lo:
        return float(lo)
    o = np.argsort(m)
    ms, ws = m[o], w[o]
    cw = np.cumsum(ws)
    n = len(ms)
    k = max(int(frac * n), 5)
    best, best_w = None, -1.0
    step = max(n // nbin, 1)
    for i in range(0, n - k, step):
        span = ms[i + k] - ms[i]
        if span <= 0:
            continue
        dens = (cw[i + k] - cw[i]) / span
        if dens > best_w:
            best_w, best = dens, 0.5 * (ms[i] + ms[i + k])
    return float(best if best is not None else np.median(ms))


# =====================================================================
# SECTION 2.  THE FOUR PER-GALAXY SHIFT ESTIMATORS
# =====================================================================

QGRID = np.linspace(0.05, 0.95, 37)


def shifts_for_galaxy(rec_c, rec_b, use_volume):
    mc, wc = _weights(rec_c, use_volume)
    mb, wb = _weights(rec_b, use_volume)
    qc, qb = wquantile(mc, wc, QGRID), wquantile(mb, wb, QGRID)
    dq = qc - qb
    return dict(
        median=float(wquantile(mc, wc, 0.5)[0] - wquantile(mb, wb, 0.5)[0]),
        mean=float(np.sum(wc * mc) - np.sum(wb * mb)),
        qshift=float(np.mean(dq)),
        qspread=float(np.std(dq)),          # how non-translational the shift is
        mode=float(wmode(mc, wc) - wmode(mb, wb)))


# =====================================================================
# SECTION 3.  REGRESSION WITH A BOOTSTRAP OVER GALAXIES
# =====================================================================

def boot_slope(x, y, n_boot, rng):
    """Slope and percentile CI, resampling GALAXIES with replacement.

    Bootstrapping over galaxies is the right unit here: it makes no assumption
    about the per-galaxy shift uncertainty, which is exactly the quantity that
    cannot be recovered from unpaired chains.  Any such error inflates the
    residual scatter and is therefore already inside the interval.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n = len(x)
    A = np.vstack([np.ones(n), x - x.mean()]).T
    slope = float(np.linalg.lstsq(A, y, rcond=None)[0][1])
    out = np.empty(n_boot)
    for i in range(n_boot):
        j = rng.integers(0, n, n)
        xb, yb = x[j], y[j]
        if xb.std() < 1e-12:
            out[i] = np.nan
            continue
        Ab = np.vstack([np.ones(n), xb - xb.mean()]).T
        out[i] = np.linalg.lstsq(Ab, yb, rcond=None)[0][1]
    out = out[np.isfinite(out)]
    return slope, np.percentile(out, [2.5, 16, 50, 84, 97.5]), out


# =====================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Stage 8 addendum: paired delta-beta on the joint chains.')
    ap.add_argument('--chaindir', default='stage7_v2')
    ap.add_argument('--cachedir', default='stage8_cache')
    ap.add_argument('--covariate', choices=['fb', 'logfr'], default='fb')
    ap.add_argument('--no-volume-correction', action='store_true')
    ap.add_argument('--no-cuts', action='store_true')
    ap.add_argument('--n-boot', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=20260812)
    a = ap.parse_args(argv)
    use_vol = not a.no_volume_correction
    rng = np.random.default_rng(a.seed)

    data = S8.load_cache(a)
    if not data:
        raise SystemExit(f'no cached chains in {a.cachedir}; run stage8 --extract')
    kept, dropped, meta = S8.apply_cuts(data, a)
    print(f'  galaxies with both arms cached: {len(data)}')
    print(f'  after the four declared cuts:   {len(kept)}')
    print(f'  volume correction: {"ON" if use_vol else "OFF"}')

    rows = []
    for g in kept:
        s = shifts_for_galaxy(data[g]['corrected'], data[g]['baseline'], use_vol)
        if a.covariate == 'fb':
            xb = np.asarray(data[g]['baseline']['fb_core'], float)
            s['x'] = float(np.median(xb[np.isfinite(xb)]))
        else:
            fr = np.asarray(data[g]['corrected']['f_r'], float)
            fr = fr[np.isfinite(fr) & (fr > 0)]
            s['x'] = float(np.log10(np.median(fr)))
        s['g'] = g
        mf = min(meta[g][arm].get('rc0_mode_frac', np.nan) for arm in S8.ARMS)
        s['mf'] = mf
        rows.append(s)

    x = np.array([r['x'] for r in rows])
    print(f'\n  covariate x: min {x.min():.4f} med {np.median(x):.4f} '
          f'max {x.max():.4f}')
    qs = np.array([r['qspread'] for r in rows])
    print(f'  translation check: per-galaxy spread of quantile shifts, '
          f'median {np.median(qs):.4f} dex, max {qs.max():.4f} dex')
    print('  (small spread => the correction really does translate the '
          'posterior,\n   so a single-number shift is a fair summary)')

    print('\n' + '=' * 74)
    print('  PAIRED  d(beta) = d[log10 m22] / d[x]   '
          'bootstrap over galaxies'.center(74))
    print('=' * 74)
    print(f'  {"estimator":<12}{"n":>4}{"slope":>10}{"68% CI":>20}'
          f'{"95% CI":>22}')
    res = {}
    for est in ('median', 'mean', 'qshift', 'mode'):
        y = np.array([r[est] for r in rows])
        sl, ci, draws = boot_slope(x, y, a.n_boot, rng)
        res[est] = (sl, ci, draws)
        print(f'  {est:<12}{len(y):>4}{sl:>+10.4f}'
              f'   [{ci[1]:+.4f},{ci[3]:+.4f}]'
              f'      [{ci[0]:+.4f},{ci[4]:+.4f}]')
    sl, ci, draws = res['qshift']
    p0 = 2 * min(float((draws > 0).mean()), float((draws < 0).mean()))
    print(f'\n  headline (qshift): d(beta) = {sl:+.4f}, '
          f'two-sided p(opposite sign) = {p0:.2e}')
    sd = 0.5 * (ci[3] - ci[1])
    if sd > 0:
        print(f'  significance {abs(sl)/sd:.1f} sigma, against the UNPAIRED '
              f'Stage 8 error of ~0.48')

    print('\n  stability against how the posterior is summarised:')
    vals = np.array([res[e][0] for e in ('median', 'mean', 'qshift', 'mode')])
    print(f'    spread across the four estimators: {vals.max()-vals.min():.4f} dex'
          f'  (values {np.round(vals,4)})')
    print('    if this spread is small relative to the CI, the result does not'
          '\n    depend on the summary choice, which is the multimodality worry.')

    print('\n  subsets (qshift estimator):')
    for lab, m in [('unimodal, modefrac > 0.9',
                    np.array([r['mf'] > 0.9 for r in rows])),
                   ('multimodal, modefrac <= 0.9',
                    np.array([r['mf'] <= 0.9 for r in rows]))]:
        if m.sum() < 5:
            continue
        y = np.array([r['qshift'] for r in rows])[m]
        sl2, ci2, _ = boot_slope(x[m], y, max(a.n_boot // 4, 2000), rng)
        print(f'    {lab:<30} n={int(m.sum()):2d}  {sl2:+.4f} '
              f'[{ci2[1]:+.4f},{ci2[3]:+.4f}]')

    print('\n  per-galaxy shifts (qshift):')
    print(f'  {"galaxy":<12}{"x":>9}{"shift":>10}{"qspread":>10}{"modefrac":>10}')
    for r in sorted(rows, key=lambda r: r['x']):
        print(f'  {r["g"]:<12}{r["x"]:>9.4f}{r["qshift"]:>+10.4f}'
              f'{r["qspread"]:>10.4f}{r["mf"]:>10.3f}')
    print('=' * 74)
    return 0


if __name__ == '__main__':
    sys.exit(main())
