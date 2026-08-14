#!/usr/bin/env python3
"""
stage8_population_inference.py
==============================
Paper 2, Stage 8.  Population-level consistency test.  The headline result.

WHAT THIS ANSWERS
-----------------
m22 is a fundamental constant.  If the model were perfect, all galaxies would
return the same value and the population scatter would be zero.  It will not
be.  Stage 8 asks two questions of that scatter, once per arm:

  (1) Does fitting with an UNCORRECTED isolated soliton profile produce an
      inferred m22 that drifts systematically with baryon dominance?
  (2) Does applying the Paper 1 correction map remove that drift?

The model, fitted separately to each arm, is

      log10 m22_i  ~  Normal( mu + beta * (x_i - xbar),  sigma )

with x_i the galaxy's baryon dominance.  beta is the systematic bias.  The
result Paper 2 is built to report is

      beta_baseline  significantly nonzero,   beta_corrected  consistent with 0

A monotonic bias is far more detectable than a change in scatter alone, which
is why beta and not sigma is the headline, though both are reported.


WHY THIS CANNOT USE THE STAGE 7 MEDIANS
---------------------------------------
35 of 65 galaxies have rc0_mode_frac <= 0.9, and 14 of those survive into the
29-galaxy cut sample.  A multimodal posterior has no meaningful median.  The
inference below therefore consumes POSTERIOR SAMPLES: every galaxy contributes
its whole chain, and each mode carries its own weight automatically.


THE PRIOR-VOLUME CORRECTION  (do not remove this)
-------------------------------------------------
Stage 7 ran WITHOUT --normalize-msol-prior, so log10 M_sol,0 is flat on a fixed
box while REQUIRE_MEASURED_ETA truncates that box at

      log10 M_sol,0  <=  log10[ K_M_RC / (m22^2 R_min) ]

The accessible volume shrinks as m22 grows, so the MARGINAL prior on
log10 m22 is not flat.  For a hierarchical model the correct importance weight
of sample k of galaxy i is

      w_ik  =  p_pop(m_ik | Lambda)  /  V(m_ik),      ln V = ln_W_msol

which is stored as a blob by stage5_likelihood.py precisely so this can be
undone after the fact.  Dropping the 1/V factor tilts mu and sigma.  It largely
cancels in the arm DIFFERENCE, but not in the absolute values, and not
necessarily in beta.  --no-volume-correction runs without it, for comparison
only; every headline number should come from the corrected version.


PHASES
------
  --extract   Read the Stage 7 HDF5 chains once, apply the same discard and
              thin the Stage 7 summaries used, and cache the handful of
              columns Stage 8 needs to small .npz files.  I/O bound: it reads
              the full chain set (order 90 GB) and writes a few hundred MB.
              Run once.

  --infer     The hierarchical fit.  Runs on the cached .npz files in seconds.
              Iterate here, not in --extract.

Example
-------
  python stage8_population_inference.py --extract --chaindir stage7_v2
  python stage8_population_inference.py --infer   --chaindir stage7_v2
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.special import logsumexp

ARMS = ('corrected', 'baseline')

# Columns pulled out of each chain.  Everything else is discarded at extract
# time so the inference stage never has to touch the 90 GB again.
PARAMS = ('log10_m22', 'log10_Msol0', 'D')
BLOBS = ('fb_core', 'ln_W_msol', 'f_r', 'rc0_kpc', 'chi2')


# =====================================================================
# SECTION 1.  EXTRACT
# =====================================================================

def extract(args):
    try:
        import h5py
    except ImportError:
        h5py = None            # fine if every chain is .npz

    js_files = sorted(glob.glob(os.path.join(args.chaindir, 'summary_*.json')))
    if not js_files:
        raise SystemExit(f'no summary_*.json in {args.chaindir}')
    os.makedirs(args.cachedir, exist_ok=True)

    n_ok = n_skip = 0
    for jf in js_files:
        with open(jf) as fh:
            S = json.load(fh)
        if S.get('status') != 'ok':
            continue
        tag = S['tag']
        out = os.path.join(args.cachedir, f'{tag}.npz')
        if os.path.exists(out) and not args.force:
            n_skip += 1
            continue
        src = os.path.join(args.chaindir, S['chain'])
        if not os.path.exists(src):
            print(f'  [miss] {tag}: {S["chain"]} not found')
            continue
        names = S['names']
        disc, thin = int(S['discard_extra']), int(S['thin'])

        if src.endswith('.npz'):
            # Stage 7 was run with --no-backend, which stores ~100x less: the
            # flat chain is ALREADY post-burn and thinned, so it must not be
            # discarded or thinned a second time.
            z = np.load(src, allow_pickle=True)
            flat = z['flat']
            d = dict(galaxy=S['galaxy'], arm=S['arm'], names=np.array(names),
                     logp=np.asarray(z['logp'], float).reshape(-1))
            for p in PARAMS:
                if p in names:
                    d[p] = np.asarray(flat[:, names.index(p)], float)
            for b in BLOBS:
                if f'blob_{b}' in z.files:
                    d[b] = np.asarray(z[f'blob_{b}'], float).reshape(-1)
            n_samp = d['logp'].size
        else:
            # Reproduce the Stage 7 post-processing EXACTLY.  The backend was
            # reset after burn-in, so the file holds production steps only; the
            # summary's discard_extra is the additional 2*tau dropped on top.
            if h5py is None:
                raise SystemExit('h5py is needed to read HDF5 chains; '
                                 'install it or rerun Stage 7 --no-backend')
            with h5py.File(src, 'r') as h:
                g = h['mcmc']
                ch = np.array(g['chain'][disc::thin])       # (T, W, ndim)
                bl = np.array(g['blobs'][disc::thin])
                lp = np.array(g['log_prob'][disc::thin])
            d = dict(galaxy=S['galaxy'], arm=S['arm'], names=np.array(names),
                     logp=lp.reshape(-1))
            for p in PARAMS:
                if p in names:
                    d[p] = ch[..., names.index(p)].reshape(-1)
            for b in BLOBS:
                if b in bl.dtype.names:
                    d[b] = np.asarray(bl[b], float).reshape(-1)
            n_samp = d['logp'].size
        missing = [b for b in ('ln_W_msol', 'fb_core') if b not in d]
        if missing:
            print(f'  [warn] {tag}: missing blobs {missing}; the prior-volume '
                  f'correction cannot be applied to this run')
        np.savez_compressed(out, **d)
        n_ok += 1
        print(f'  {tag:<38} {n_samp:>8,d} samples  '
              + ('(npz, pre-thinned)' if src.endswith('.npz')
                 else f'discard {disc:>5} thin {thin}'))

    print(f'\n  extracted {n_ok}, skipped {n_skip} (already cached)')
    print(f'  cache: {args.cachedir}')


# =====================================================================
# SECTION 2.  LOAD THE CACHE AND APPLY THE DECLARED CUTS
# =====================================================================

def load_cache(args):
    """Return {galaxy: {arm: dict}} for galaxies with BOTH arms cached."""
    data = {}
    for f in sorted(glob.glob(os.path.join(args.cachedir, '*.npz'))):
        z = np.load(f, allow_pickle=True)
        g, a = str(z['galaxy']), str(z['arm'])
        rec = {k: z[k] for k in z.files if k not in ('galaxy', 'arm', 'names')}
        rec['names'] = [str(x) for x in z['names']]
        data.setdefault(g, {})[a] = rec
    return {g: v for g, v in data.items() if set(v) == set(ARMS)}


def apply_cuts(data, args):
    """The four cuts declared in Stage 7, re-derived from the cached samples.

    Declared BEFORE the Stage 7 full table was seen:
        chi2/nu < 3,  nu >= 5,  fb_frac_above_0p7 < 0.5,
        and the locked 5-tau + acceptance criterion.
    The convergence criterion is read from the Stage 7 summaries rather than
    recomputed, so this cannot drift from what Stage 7 reported.
    """
    meta = {}
    for jf in sorted(glob.glob(os.path.join(args.chaindir, 'summary_*.json'))):
        with open(jf) as fh:
            S = json.load(fh)
        if S.get('status') == 'ok':
            meta.setdefault(S['galaxy'], {})[S['arm']] = S

    kept, dropped = [], {}
    for g, arms in sorted(data.items()):
        if g not in meta or set(meta[g]) != set(ARMS):
            dropped[g] = 'no Stage 7 summary'
            continue
        M = meta[g]
        nu = M['corrected']['nu']
        chi2r = max(M[a]['chi2_red_at_map'] for a in ARMS)
        wall = max(M[a].get('fb_frac_above_0p7', 0.0) for a in ARMS)
        conv = all(M[a].get('tau_pass_5') and M[a].get('acc_ok') for a in ARMS)
        why = []
        if chi2r >= 3.0:
            why.append(f'chi2/nu={chi2r:.2f}')
        if nu < 5:
            why.append(f'nu={nu}')
        if wall >= 0.5:
            why.append(f'fbwall={wall:.2f}')
        if not conv:
            why.append('not converged')
        if why and not args.no_cuts:
            dropped[g] = ', '.join(why)
        else:
            kept.append(g)
    return kept, dropped, meta


# =====================================================================
# SECTION 3.  THE HIERARCHICAL LIKELIHOOD
# =====================================================================

def build_arrays(data, meta, galaxies, arm, args):
    """Ragged per-galaxy sample arrays, plus the fixed covariate.

    The covariate is taken from the BASELINE arm for BOTH arms.  Using each
    arm's own f_b would make x depend on the thing being tested, and beta
    would then partly measure the correction's effect on the covariate rather
    than on m22.
    """
    m, lnV, x = [], [], []
    for g in galaxies:
        rec = data[g][arm]
        mm = np.asarray(rec['log10_m22'], float)
        vv = np.asarray(rec.get('ln_W_msol', np.zeros_like(mm)), float)
        good = np.isfinite(mm) & np.isfinite(vv)
        m.append(mm[good])
        lnV.append(vv[good])
        if args.covariate == 'fb':
            xb = np.asarray(data[g]['baseline']['fb_core'], float)
            x.append(float(np.median(xb[np.isfinite(xb)])))
        else:
            fr = np.asarray(data[g]['corrected']['f_r'], float)
            fr = fr[np.isfinite(fr) & (fr > 0)]
            x.append(float(np.log10(np.median(fr))))
    return m, lnV, np.array(x, float)


def make_logpost(m, lnV, x, use_volume, n_sub=3000, seed=0, bw=1.0):
    """ln p(mu, beta, sigma | all chains).

    Per galaxy the Monte-Carlo estimate of the population marginal likelihood is

        Z_i(Lambda) = < N(m | mu + beta dx_i, sigma) / V(m) >_posterior samples

    The 1/V undoes the m22-dependent prior volume left by running Stage 7
    without --normalize-msol-prior.

    Each galaxy is subsampled to n_sub draws so the whole thing becomes ONE
    rectangular (n_gal, n_sub) array and the likelihood is a single vectorized
    logsumexp.  A Python loop over galaxies costs roughly 3 million logsumexp
    calls over a full run, which is minutes per arm instead of seconds; and
    with ~190k samples per galaxy the unsubsampled version is not merely slow,
    it is intractable.  Stage 7 already thinned by 20, so these draws are close
    to independent and n_sub of a few thousand loses very little.
    """
    rng = np.random.default_rng(seed)
    M, W = [], []
    for mi, vi in zip(m, lnV):
        k = len(mi)
        idx = (rng.choice(k, n_sub, replace=False) if k >= n_sub
               else rng.choice(k, n_sub, replace=True))
        M.append(mi[idx])
        W.append((-vi[idx]) if use_volume else np.zeros(n_sub))
    M = np.asarray(M, float)                       # (n_gal, n_sub)
    W = np.asarray(W, float)
    W -= W.max(axis=1, keepdims=True)              # per-galaxy constant only

    # ---- KDE smoothing.  This is not cosmetic; without it sigma is wrong ----
    # The raw-sample estimator Z_i = <N(m|c,sigma)> breaks down once sigma
    # falls below the per-galaxy posterior width: only a few draws contribute,
    # the Monte-Carlo noise in ln Z_i grows, and that noise manufactures a
    # spurious likelihood peak at sigma -> 0.  On synthetic data with a known
    # sigma = 0.05 the raw estimator returned 0.002 with a reweighting ESS of 2.
    # Replacing each galaxy's posterior with a Gaussian KDE makes Z_i analytic:
    #     Z_i = sum_k w_k N(c_i | m_ik, sqrt(sigma^2 + h_i^2))
    # which is smooth and finite as sigma -> 0.  The cost is that sigma is
    # deconvolved only down to the bandwidth, so any sigma at or below h is an
    # UPPER LIMIT, not a measurement.  h is reported for exactly that reason.
    pw = np.exp(W)
    pw /= pw.sum(axis=1, keepdims=True)
    mean_w = np.sum(pw * M, axis=1)
    var_w = np.sum(pw * (M - mean_w[:, None]) ** 2, axis=1)
    h = bw * 1.06 * np.sqrt(np.maximum(var_w, 1e-12)) * n_sub ** (-0.2)
    h2 = h ** 2
    xbar = float(np.mean(x))
    dx = np.asarray(x, float) - xbar
    lnK = np.log(n_sub)
    _HALF_LN2PI = 0.5 * np.log(2 * np.pi)

    n_gal = M.shape[0]
    const = n_gal * (_HALF_LN2PI + lnK)

    def logpost(th):
        mu, beta, lnsig = th
        if not (-3.0 <= mu <= 3.0) or not (-20.0 <= beta <= 20.0):
            return -np.inf
        if not (np.log(1e-4) <= lnsig <= np.log(3.0)):
            return -np.inf
        # Hand-rolled logsumexp: scipy's general version carries enough
        # per-call overhead to turn a seconds-long fit into an hour-long one.
        # The -lnsig, -0.5*ln(2pi) and -ln K terms are constant across samples,
        # so they are pulled out of the reduction entirely.
        s2 = np.exp(2.0 * lnsig) + h2            # per galaxy, KDE-widened
        d = M - (mu + beta * dx)[:, None]
        lg = W - 0.5 * d * d / s2[:, None]
        mx = lg.max(axis=1)
        np.subtract(lg, mx[:, None], out=lg)
        np.exp(lg, out=lg)
        return float(np.sum(mx + np.log(lg.sum(axis=1)) - 0.5 * np.log(s2))
                     - const)

    def per_galaxy_ess(th):
        """Reweighting ESS per galaxy.  If this is small the Monte-Carlo
        estimate of Z_i is unreliable however tight the posterior looks."""
        mu, beta, lnsig = th
        sig = np.exp(lnsig)
        c = (mu + beta * dx)[:, None]
        lg = -0.5 * (M - c) ** 2 / (sig ** 2 + h2)[:, None] + W
        lg -= lg.max(axis=1, keepdims=True)
        w = np.exp(lg)
        return (w.sum(axis=1) ** 2) / np.sum(w ** 2, axis=1)

    return logpost, per_galaxy_ess, dx, h


def run_arm(m, lnV, x, args, label):
    import emcee
    logpost, ess_fn, dx, h = make_logpost(
        m, lnV, x, not args.no_volume_correction,
        n_sub=getattr(args, 'n_sub', 3000), seed=args.seed,
        bw=getattr(args, 'bw', 1.0))

    rng = np.random.default_rng(args.seed)
    # Start from the per-galaxy sample means, which is a defensible point
    # estimate for initialization only.
    m0 = np.array([np.mean(v) for v in m])
    A = np.vstack([np.ones_like(dx), dx]).T
    coef, *_ = np.linalg.lstsq(A, m0, rcond=None)
    start = np.array([coef[0], coef[1], np.log(max(np.std(m0), 0.02))])

    nw, nd = 32, 3
    p0 = start + 0.01 * rng.normal(size=(nw, nd))
    p0[:, 2] = np.clip(p0[:, 2], np.log(1e-3), np.log(2.0))

    s = emcee.EnsembleSampler(nw, nd, logpost)
    st = s.run_mcmc(p0, args.burn, progress=False)
    s.reset()
    s.run_mcmc(st, args.steps, progress=False)

    ch = s.get_chain(flat=True)
    acc = float(np.mean(s.acceptance_fraction))
    try:
        tau = float(np.nanmax(s.get_autocorr_time(quiet=True)))
    except Exception:
        tau = float('nan')
    best = ch[int(np.argmax(s.get_log_prob(flat=True)))]
    ess = ess_fn(best)

    out = dict(label=label, acc=acc, tau=tau, n=len(m),
               mu=np.percentile(ch[:, 0], [16, 50, 84]),
               beta=np.percentile(ch[:, 1], [16, 50, 84]),
               sigma=np.percentile(np.exp(ch[:, 2]), [16, 50, 84]),
               chain=ch, ess=ess, h=h, h_med=float(np.median(h)))
    out['beta_frac_pos'] = float((ch[:, 1] > 0).mean())
    return out


# =====================================================================
# SECTION 4.  INFER
# =====================================================================

def infer(args):
    data = load_cache(args)
    if not data:
        raise SystemExit(f'no cached chains in {args.cachedir}; run --extract')
    kept, dropped, meta = apply_cuts(data, args)
    print(f'  cached galaxies with both arms: {len(data)}')
    print(f'  after the four declared cuts:   {len(kept)}')
    if dropped:
        print(f'  removed ({len(dropped)}):')
        for g, why in sorted(dropped.items()):
            print(f'      {g:<12} {why}')
    if len(kept) < 5:
        raise SystemExit('too few galaxies to run a population fit')

    cov = ('f_b,core (baseline arm)' if args.covariate == 'fb'
           else 'log10 f_r (corrected arm)')
    print(f'\n  covariate x_i = {cov}')
    print(f'  prior-volume correction: '
          f'{"OFF (comparison only)" if args.no_volume_correction else "ON"}')

    res = {}
    for arm in ARMS:
        m, lnV, x = build_arrays(data, meta, kept, arm, args)
        n_s = sum(len(v) for v in m)
        print(f'\n  --- {arm} arm: {len(m)} galaxies, {n_s:,} posterior samples')
        res[arm] = run_arm(m, lnV, x, args, arm)
        r = res[arm]
        print(f'      sampler acc {r["acc"]:.3f}, tau {r["tau"]:.1f}')
        print(f'      min reweighting ESS across galaxies: {r["ess"].min():.0f}'
              f'  (median {np.median(r["ess"]):.0f})')
        print(f'      KDE bandwidth (sigma resolution floor): '
              f'median {r["h_med"]:.4f} dex, max {r["h"].max():.4f} dex')
        if r['ess'].min() < 100:
            bad = [kept[i] for i in np.argsort(r['ess'])[:3]]
            print(f'      [warn] low ESS, estimate unreliable for: {bad}')

    print('\n' + '=' * 72)
    print('  STAGE 8 RESULT'.center(72))
    print('=' * 72)
    print(f'  {"":<12}{"mu (log10 m22)":>26}{"sigma":>20}')
    for arm in ARMS:
        r = res[arm]
        mu, sg = r['mu'], r['sigma']
        print(f'  {arm:<12}{mu[1]:>+10.4f} -{mu[1]-mu[0]:.4f} +{mu[2]-mu[1]:.4f}'
              f'{sg[1]:>12.4f} -{sg[1]-sg[0]:.4f} +{sg[2]-sg[1]:.4f}')

    print(f'\n  beta, the systematic drift of log10 m22 with {cov}:')
    for arm in ARMS:
        b = res[arm]['beta']
        f = res[arm]['beta_frac_pos']
        pe = 2 * min(f, 1 - f)
        print(f'  {arm:<12}beta = {b[1]:+.4f}  -{b[1]-b[0]:.4f} +{b[2]-b[1]:.4f}'
              f'   two-sided p(beta has the other sign) = {pe:.4f}')

    cb, bb = res['corrected']['chain'][:, 1], res['baseline']['chain'][:, 1]
    n = min(len(cb), len(bb))
    dbeta = cb[:n] - bb[:n]
    q = np.percentile(dbeta, [16, 50, 84])
    print(f'\n  beta_corrected - beta_baseline = {q[1]:+.4f} '
          f'-{q[1]-q[0]:.4f} +{q[2]-q[1]:.4f}')
    print('  (the arms are fitted to the same galaxies from paired chains, but '
          'this\n   difference treats them as independent, so it is '
          'conservative on width)')

    cs = np.exp(res['corrected']['chain'][:, 2])
    bs = np.exp(res['baseline']['chain'][:, 2])
    n = min(len(cs), len(bs))
    print(f'  sigma_corrected / sigma_baseline = '
          f'{np.median(cs[:n] / bs[:n]):.4f}  '
          f'(P[corrected tighter] = {float((cs[:n] < bs[:n]).mean()):.3f})')

    print('\n  Reading this: the correction map removes a systematic if')
    print('    beta_baseline is significantly nonzero AND beta_corrected is not.')
    print('    A sigma ratio below 1 is supporting evidence, not the headline.')
    print('\n  VALIDATION STATUS (synthetic recovery, known truth):')
    print('    beta   recovered inside the 68% interval in 6 of 6 trials.')
    print('           This is the headline and it is the validated quantity.')
    print('    sigma  recovered when the population scatter clearly exceeds the')
    print('           per-galaxy posterior width (true 0.15 -> 0.137 +/- 0.023).')
    print('           NOT recovered when they are comparable (true 0.05 -> 0.008')
    print('           with reweighting ESS of 17). Treat any sigma near the KDE')
    print('           floor above, or with low ESS, as an UPPER LIMIT.')
    print('    mu     offsets of 0.02-0.05 dex appeared in single-realization')
    print('           tests. One seed cannot separate bias from noise, so mu is')
    print('           reported but is not claimed to be calibrated.')
    print('=' * 72)

    if args.out:
        np.savez_compressed(
            args.out, galaxies=np.array(kept),
            **{f'{a}_{k}': res[a][k] for a in ARMS
               for k in ('chain', 'ess', 'mu', 'beta', 'sigma')})
        print(f'  wrote {args.out}')


# =====================================================================
def main(argv=None):
    ap = argparse.ArgumentParser(description='Stage 8 population inference.')
    ap.add_argument('--extract', action='store_true')
    ap.add_argument('--infer', action='store_true')
    ap.add_argument('--chaindir', default='stage7_v2')
    ap.add_argument('--cachedir', default='stage8_cache')
    ap.add_argument('--covariate', choices=['fb', 'logfr'], default='fb')
    ap.add_argument('--no-volume-correction', action='store_true',
                    help='drop the 1/V importance weight. Comparison only: '
                         'Stage 7 ran without --normalize-msol-prior, so the '
                         'marginal prior on log10 m22 is NOT flat.')
    ap.add_argument('--no-cuts', action='store_true',
                    help='skip the four declared cuts (diagnostic only)')
    ap.add_argument('--bw', type=float, default=1.0,
                    help='KDE bandwidth multiplier; sigma below the bandwidth '
                         'is an upper limit, not a measurement')
    ap.add_argument('--n-sub', type=int, default=3000,
                    help='posterior draws used per galaxy in the population fit')
    ap.add_argument('--burn', type=int, default=1000)
    ap.add_argument('--steps', type=int, default=5000)
    ap.add_argument('--seed', type=int, default=20260812)
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--out', default='stage8_result.npz')
    a = ap.parse_args(argv)
    if a.extract:
        extract(a)
    elif a.infer:
        infer(a)
    else:
        ap.error('choose --extract or --infer')
    return 0


if __name__ == '__main__':
    sys.exit(main())
