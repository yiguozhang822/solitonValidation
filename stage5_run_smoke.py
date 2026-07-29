#!/usr/bin/env python3
"""
stage5_run_smoke.py
===================
Paper 2, Stage 5.  Likelihood + single-galaxy MCMC smoke test.

Procedure 8: emcee, 200 walkers, a = 2, 500 burn then reset, >= 2000
production, acceptance fraction in [0.1, 0.7], chain length reported in
autocorrelation times.  Procedure 9 (N_points vs N_free) is printed.

Recommended order
-----------------
1.  --prior-only                 likelihood off; marginals must match priors
2.  --mode baseline              uncorrected isolated soliton
3.  --mode corrected             correction map applied
4.  --halo-mode additive         settles Stage 4's DECISION C1 REVISED, which
                                 says explicitly that Stage 5 owes a
                                 delta chi^2 and a parameter shift for
                                 piecewise vs additive on one galaxy

Example
-------
python stage5_run_smoke.py --galaxy NGC2403 \
    --massmodels MassModels_Lelli2016c.mrt \
    --library data.csv \
    --meta-csv selected_galaxies.csv --meta-mrt SPARC_Lelli2016c.mrt \
    --mode corrected --outdir stage5_out
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

import emcee

import forward_model as fm
import stage5_likelihood as L


# ---------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------

def initial_ball(logpost, ctx, nwalkers, rng, n_pre):
    best_th, best_lp, n_ok = None, -np.inf, 0
    for _ in range(n_pre):
        th = L.sample_init_proposal(rng, ctx)
        lp = logpost(th)[0]
        if np.isfinite(lp):
            n_ok += 1
            if lp > best_lp:
                best_lp, best_th = lp, th
    if best_th is None:
        raise RuntimeError(
            f'No finite posterior in {n_pre} pre-search draws for '
            f'{ctx.gal.name}. Run forward_model.py --scan first: the map box '
            f'may be empty for this galaxy over the whole prior.')

    scales = np.array([0.02 * ctx.D0 if n == 'D' else L.JITTER[n]
                       for n in ctx.names], float)
    p0 = np.empty((nwalkers, ctx.ndim))
    for i in range(nwalkers):
        for _try in range(2000):
            cand = best_th + scales * rng.normal(size=ctx.ndim)
            if np.isfinite(logpost(cand)[0]):
                p0[i] = cand
                break
        else:
            raise RuntimeError(f'could not seed walker {i} with a finite '
                               f'posterior; shrink JITTER')
    return p0, best_th, best_lp, n_ok / float(n_pre)


# ---------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------

def figure_overlay(ctx, flat, logp, path, rng, ndraw=120):
    i_best = int(np.nanargmax(logp))
    out, mod = L.log_likelihood(flat[i_best], ctx, return_model=True)
    if mod is None:
        print('  [skip] overlay: best sample is invalid')
        return None
    chi2 = out[1]

    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(7.4, 6.6), sharex=True,
        gridspec_kw=dict(height_ratios=[3, 1], hspace=0.06))

    for k in rng.choice(len(flat), size=min(ndraw, len(flat)), replace=False):
        _, m = L.log_likelihood(flat[k], ctx, return_model=True)
        if m is not None:
            ax.plot(m['R'], m['V_model'], color='#1b9e77', alpha=0.05,
                    lw=0.8, zorder=1)

    ax.errorbar(mod['R'], mod['Vobs'], yerr=mod['sig'], fmt='o', ms=4,
                color='k', ecolor='0.4', elinewidth=1, capsize=2,
                label='SPARC, rescaled by $D$ and $i$', zorder=6)
    ax.plot(mod['R'], mod['V_model'], color='#1b9e77', lw=2.4,
            label='$V_{\\rm model}$', zorder=5)
    ax.plot(mod['R'], mod['V_bar'], color='#8c6d31', lw=1.6, ls='--',
            label='$V_{\\rm bar}$', zorder=4)
    ax.plot(mod['R'], mod['V_sol'], color='#d95f02', lw=1.8, ls='-.',
            label='$V_{\\rm sol}$', zorder=4)
    ax.plot(mod['R'], mod['V_halo'], color='#7570b3', lw=1.6, ls=':',
            label='$V_{\\rm NFW}$', zorder=4)
    d = mod['diag']
    ax.axvline(d['rc0_kpc'], color='gray', lw=0.8, ls=':')
    ax.axvline(d['rc_kpc'], color='#d95f02', lw=0.8, ls=':')

    nu = ctx.n_points - ctx.ndim
    ax.set_ylabel('$V$  [km s$^{-1}$]')
    ax.set_title(f'{ctx.gal.name}   {"corrected" if ctx.apply_correction else "baseline"}'
                 f'   {ctx.halo_mode}\n'
                 rf'$\chi^2$ = {chi2:.1f},  $N$ = {ctx.n_points},  '
                 rf'$\nu$ = {nu},  $\chi^2/\nu$ = {chi2 / max(nu, 1):.2f}',
                 fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)
    ax.set_ylim(0, max(mod['Vobs'].max(), mod['V_model'].max()) * 1.25)

    r = (mod['Vobs'] - mod['V_model']) / mod['sig']
    axr.axhspan(-1, 1, color='0.88', zorder=0)
    axr.axhline(0, color='k', lw=0.8)
    axr.plot(mod['R'], r, 'o', ms=4, color='#1b9e77')
    axr.set_xlabel('$R$  [kpc]')
    axr.set_ylabel(r'$\Delta V/\sigma$')
    axr.grid(alpha=0.25)

    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    return dict(chi2=float(chi2), nu=int(nu),
                fb_core=float(d['fb_core']), eta=float(d['eta']),
                rc0_kpc=float(d['rc0_kpc']), rc_kpc=float(d['rc_kpc']),
                f_r=float(d['f_r']), f_rho=float(d['f_rho']),
                mass_closure=float(d['mass_closure']))


def figure_map_domain(blobs, path, title):
    fb, eta = blobs['fb_core'], blobs['eta']
    ok = np.isfinite(fb) & np.isfinite(eta) & (eta > 0)
    if ok.sum() == 0:
        return
    fig, ax = plt.subplots(figsize=(5.8, 4.8))
    ax.hexbin(fb[ok], eta[ok], gridsize=45, yscale='log', mincnt=1, cmap='viridis')
    lo_f, hi_f = fm.BOX_FB
    lo_e, hi_e = fm.BOX_ETA
    ax.plot([lo_f, hi_f, hi_f, lo_f, lo_f], [lo_e, lo_e, hi_e, hi_e, lo_e],
            color='crimson', lw=1.8, ls='--', label='Paper 1 library box')
    ax.set_xlabel(r'$f_{b,\rm core}$')
    ax.set_ylabel(r'$\eta$')
    ax.set_yscale('log')
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, frameon=False)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def figure_closure(blobs, path):
    mc = blobs['mass_closure']
    ok = np.isfinite(mc)
    if ok.sum() == 0:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    ax.hist(mc[ok], bins=60, color='#7570b3')
    ax.axvline(1.0, color='k', lw=1.2)
    ax.axvspan(0.95, 1.05, color='0.85', zorder=0)
    ax.set_xlabel(r'$f_\rho f_r^3$  (mass closure)')
    ax.set_ylabel('posterior samples')
    ax.set_title('Two-scalar reconstruction fidelity over the posterior',
                 fontsize=9)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def figure_traces(chain, labels, path):
    ndim = chain.shape[2]
    fig, axes = plt.subplots(ndim, 1, figsize=(7.5, 1.4 * ndim), sharex=True)
    axes = np.atleast_1d(axes)
    for k in range(ndim):
        axes[k].plot(chain[:, :, k], color='k', alpha=0.03, lw=0.5)
        axes[k].set_ylabel(labels[k], fontsize=8)
        axes[k].grid(alpha=0.2)
    axes[-1].set_xlabel('step')
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)


def figure_corner(flat, labels, path):
    try:
        import corner
    except ImportError:
        print('  [skip] corner not installed')
        return
    fig = corner.corner(flat, labels=labels, quantiles=[0.16, 0.5, 0.84],
                        show_titles=True, title_fmt='.3f',
                        title_kwargs=dict(fontsize=8),
                        label_kwargs=dict(fontsize=9))
    fig.savefig(path, dpi=130, bbox_inches='tight')
    plt.close(fig)


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--galaxy', required=True)
    ap.add_argument('--massmodels', default='MassModels_Lelli2016c.mrt')
    ap.add_argument('--library', default='data.csv')
    ap.add_argument('--meta-csv', default='selected_galaxies.csv')
    ap.add_argument('--meta-mrt', default='SPARC_Lelli2016c.mrt')
    ap.add_argument('--mode', choices=['corrected', 'baseline'], default='corrected')
    ap.add_argument('--halo-mode', choices=['piecewise', 'additive'], default=None,
                    help='overrides forward_model.HALO_MODE for this run')
    ap.add_argument('--inner-extrap', default=None,
                    choices=['powerlaw', 'solid_body', 'flat'])
    ap.add_argument('--walkers', type=int, default=200)
    ap.add_argument('--burn', type=int, default=500)
    ap.add_argument('--steps', type=int, default=2000)
    ap.add_argument('--thin', type=int, default=1)
    ap.add_argument('--floor-kms', type=float, default=0.0)
    ap.add_argument('--floor-frac', type=float, default=0.0)
    ap.add_argument('--normalize-msol-prior', action='store_true',
                    help='make p(log10 M_sol,0 | m22) proper over the interval '
                         'REQUIRE_MEASURED_ETA leaves open')
    ap.add_argument('--prior-only', action='store_true')
    ap.add_argument('--no-fast-map', action='store_true',
                    help='use CorrectionMap instead of the exact Xi=0 collapse')
    ap.add_argument('--fit-bulge', choices=['auto', 'yes', 'no'], default='auto')
    ap.add_argument('--n-pre', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=20260727)
    ap.add_argument('--outdir', default='stage5_out')
    ap.add_argument('--force', action='store_true',
                    help='overwrite an existing run with the same tag')
    ap.add_argument('--moves', choices=['stretch', 'de'], default='stretch',
                    help="'stretch' is procedure 8 as locked: StretchMove(a=2), "
                         "following Li et al. 2020. 'de' is DEMove 0.8 + "
                         "DESnookerMove 0.2, which adapts to curved "
                         "degeneracies that affine invariance does not help "
                         "with. This changes sampler EFFICIENCY only; the "
                         "posterior is identical either way.")
    ap.add_argument('--fb-ceiling', type=float, default=None,
                    help='DIAGNOSTIC: override BOX_FB[1] in the in_box test. '
                         'Permitted with --mode baseline only, because the '
                         'Chebyshev map must not be evaluated outside the '
                         'domain it was fitted on.')
    args = ap.parse_args(argv)

    os.makedirs(args.outdir, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    if args.inner_extrap:
        fm.INNER_EXTRAP = args.inner_extrap
    if args.halo_mode:
        fm.HALO_MODE = args.halo_mode

    # r200/M200/c200/V200 are recomputed from the posterior at the end, so the
    # in-loop bisection is pure overhead. This only takes effect if
    # forward_model.py has been patched to consult the flag; hasattr is checked
    # BEFORE assignment so that setting it cannot mask an unpatched module.
    _has_scalar_flag = hasattr(fm, 'DERIVE_SCALARS_IN_FORWARD')
    if _has_scalar_flag:
        fm.DERIVE_SCALARS_IN_FORWARD = False

    tag = f'{args.galaxy}_{args.mode}_{fm.HALO_MODE}'
    if args.prior_only:
        tag += '_prioronly'
    if args.floor_kms or args.floor_frac:
        tag += f'_floor{args.floor_kms:g}k{args.floor_frac:g}f'
    if not args.normalize_msol_prior:
        tag += '_flatmsol'
    if args.fb_ceiling is not None:
        tag += f'_fbceil{args.fb_ceiling:g}'
    if args.moves != 'stretch':
        tag += f'_{args.moves}'

    # A run that differs only in the floor or the prior normalisation used to
    # collide with the unfloored run and overwrite it silently.
    _guard = os.path.join(args.outdir, f'summary_{tag}.json')
    if os.path.exists(_guard) and not args.force:
        raise SystemExit(f'{_guard} already exists. Pass --force to overwrite, '
                         f'or use a different --outdir.')

    # ---- data -------------------------------------------------------
    gals = fm.read_massmodels(args.massmodels)
    if args.galaxy not in gals:
        ap.error(f'{args.galaxy} not in {args.massmodels}')
    gal = gals[args.galaxy]
    meta = L.load_meta(args.galaxy, args.meta_csv, args.meta_mrt)

    cmap_full = fm.CorrectionMap(args.library)
    if args.no_fast_map:
        cmap = cmap_full
        fastnote = 'CorrectionMap (56-term, full)'
    else:
        cmap = L.Xi0Map(cmap_full)
        fastnote = (f'Xi0Map (21-term exact collapse, verified on '
                    f'{cmap.n_verify} nodes to {cmap.verify_error:.1e})')

    if args.fb_ceiling is not None:
        if args.mode != 'baseline':
            ap.error('--fb-ceiling is permitted with --mode baseline only. The '
                     'corrected arm evaluates the Chebyshev map, which is not '
                     'valid above f_b = 0.8.')
        # Safe here and only here: the uncorrected arm never calls cmap, so
        # BOX_FB enters solely through the in_box test. The Xi0Map verification
        # has already run against the unmodified box above.
        fm.BOX_FB = (fm.BOX_FB[0], float(args.fb_ceiling))
        print(f'  [diagnostic] BOX_FB ceiling overridden to {args.fb_ceiling}; '
              f'this run is NOT a Paper 2 arm')

    ctx = L.Context(gal, cmap, meta['D0'], meta['eD0'], meta['inc0'],
                    meta['einc0'],
                    fit_bulge=None if args.fit_bulge == 'auto'
                    else args.fit_bulge == 'yes',
                    apply_correction=(args.mode == 'corrected'),
                    floor_kms=args.floor_kms, floor_frac=args.floor_frac,
                    normalize_msol_prior=args.normalize_msol_prior)

    print(f'\n=== Stage 5 smoke test: {gal.name} '
          f'[{args.mode}, {fm.HALO_MODE}] ===')
    print(f'  metadata from {meta.get("src")}')
    print(f'  D0 = {ctx.D0:.3f} +/- {ctx.eD0:.3f} Mpc, '
          f'inc0 = {ctx.inc0:.1f} +/- {ctx.einc0:.1f} deg'
          + (f", Q = {meta['Q']}" if 'Q' in meta else ''))
    print(f'  R in [{gal.Rmin:.3f}, {gal.Rmax:.3f}] kpc, '
          f'bulge fitted: {ctx.fit_bulge}')
    print(f'  correction map: {fastnote}')
    print(f'  INNER_EXTRAP = {fm.INNER_EXTRAP}, '
          f'REQUIRE_MEASURED_ETA = {fm.REQUIRE_MEASURED_ETA}')
    print(f'  free parameters ({ctx.ndim}): {ctx.names}')
    if ctx.fixed:
        print(f'  fixed: {ctx.fixed}')
    print(f'  procedure 9: N_points = {ctx.n_points} vs N_free = {ctx.ndim} -> '
          f'{"PASS" if ctx.n_points >= ctx.ndim else "FAIL"}')

    if fm.HALO_MODE == 'piecewise' and not _has_scalar_flag:
        print('  [warn] forward_model calls derive_halo_scalars() on every '
              'evaluation.\n'
              '         That is a 120-step bisection per likelihood call and it '
              'dominates\n'
              '         the runtime. r200/M200/c200/V200 are recomputed from the '
              'posterior\n'
              '         at the end of this script, so the in-loop call buys '
              'nothing.\n'
              '         See the note accompanying this file for the two-line '
              'patch.')

    # ---- posterior --------------------------------------------------
    logpost = L.make_log_posterior(ctx, prior_only=args.prior_only)
    nwalkers = max(args.walkers, 2 * ctx.ndim + 2)
    if nwalkers != args.walkers:
        print(f'  [note] walkers raised {args.walkers} -> {nwalkers}')

    if args.prior_only:
        # With --normalize-msol-prior the conditional prior truncates
        # log10 M_sol,0 at cap(m22, D), so an unconditional draw is often
        # rejected. Resample rather than start walkers on -inf.
        p0 = np.empty((nwalkers, ctx.ndim))
        n_draw = 0
        for i in range(nwalkers):
            for _ in range(100000):
                th = L.sample_prior(rng, ctx)
                n_draw += 1
                if np.isfinite(logpost(th)[0]):
                    p0[i] = th
                    break
            else:
                raise RuntimeError('could not draw a finite prior sample')
        best_lp, frac = np.nan, nwalkers / float(n_draw)
        print(f'  prior draws accepted: {100 * frac:.1f}%')
    else:
        t0 = time.time()
        p0, th_best, best_lp, frac = initial_ball(
            logpost, ctx, nwalkers, rng, args.n_pre)
        print(f'  pre-search: {args.n_pre} draws in {time.time() - t0:.1f}s, '
              f'{100 * frac:.1f}% finite, best logP = {best_lp:.2f}')
        t0 = time.time()
        for _ in range(300):
            logpost(th_best)
        print(f'  cost: {1e3 * (time.time() - t0) / 300:.2f} ms per likelihood '
              f'evaluation -> projected sampling time '
              f'{nwalkers * (args.burn + args.steps) * (time.time() - t0) / 300 / 60:.1f} min')

    # ---- sample -----------------------------------------------------
    if args.moves == 'stretch':
        _moves = [(emcee.moves.StretchMove(a=2.0), 1.0)]
    else:
        _moves = [(emcee.moves.DEMove(), 0.8),
                  (emcee.moves.DESnookerMove(), 0.2)]
    print(f'  move set: {args.moves}')

    sampler = emcee.EnsembleSampler(
        nwalkers, ctx.ndim, logpost,
        moves=_moves,
        blobs_dtype=L.BLOBS_DTYPE)

    # emcee seeds its proposal stream from OS entropy and exposes no seed
    # argument on the constructor, so two runs of an identical command are NOT
    # reproducible by default: only the initial walker positions come from the
    # seeded Generator above. The public random_state setter swallows
    # exceptions, so set the RandomState directly, with a fallback.
    _rs = np.random.mtrand.RandomState(args.seed + 1)
    if hasattr(sampler, '_random'):
        sampler._random = _rs
    else:
        sampler.random_state = _rs.get_state()

    t0 = time.time()
    state = sampler.run_mcmc(p0, args.burn, progress=True)
    sampler.reset()
    sampler.run_mcmc(state, args.steps, progress=True)
    wall = time.time() - t0
    print(f'  sampling wall time {wall:.1f}s')

    # ---- diagnostics ------------------------------------------------
    acc = float(np.mean(sampler.acceptance_fraction))
    acc_ok = 0.1 <= acc <= 0.7
    print(f'  acceptance fraction = {acc:.3f} -> '
          f'{"inside" if acc_ok else "OUTSIDE"} [0.1, 0.7]')

    try:
        tau = np.atleast_1d(sampler.get_autocorr_time(quiet=True))
        tau_max = float(np.nanmax(tau))
    except Exception as exc:
        tau, tau_max = np.full(ctx.ndim, np.nan), np.nan
        print(f'  [warn] autocorrelation estimate failed: {exc}')
    if np.isfinite(tau_max):
        n_tau = args.steps / tau_max
        print(f'  tau_max = {tau_max:.1f}, chain is {n_tau:.1f} tau long: '
              f'{"pass" if n_tau >= 5 else "FAIL"} at the locked 5 tau rule, '
              f'{"pass" if n_tau >= 50 else "fail"} at emcee\'s 50 tau rule')
        for n, t in zip(ctx.names, tau):
            print(f'      tau[{n:<12}] = {t:.1f}')

    extra = int(min(np.ceil(2 * tau_max), args.steps // 2)) if np.isfinite(tau_max) else 0
    flat = sampler.get_chain(discard=extra, thin=args.thin, flat=True)
    logp = sampler.get_log_prob(discard=extra, thin=args.thin, flat=True)
    braw = sampler.get_blobs(discard=extra, thin=args.thin, flat=True)
    blobs = {n: np.asarray(braw[n], float) for n, _ in L.BLOBS_DTYPE}
    print(f'  post-burn samples: {flat.shape[0]} (extra discard {extra})')

    # ---- summary ----------------------------------------------------
    summary = {}
    print('\n  parameter          16%         50%         84%')
    for k, n in enumerate(ctx.names):
        q = np.percentile(flat[:, k], [16, 50, 84])
        summary[n] = dict(q16=float(q[0]), q50=float(q[1]), q84=float(q[2]))
        print(f'  {n:<14} {q[0]:>10.4f}  {q[1]:>10.4f}  {q[2]:>10.4f}')

    derived = {}
    box_occ = {}
    if not args.prior_only:
        chi2 = blobs['chi2']
        nu = ctx.n_points - ctx.ndim
        ib = int(np.nanargmax(logp))
        print(f'\n  chi2 at max-posterior sample = {chi2[ib]:.2f}, '
              f'nu = {nu}, chi2/nu = {chi2[ib] / max(nu, 1):.3f}')
        for key, box in (('fb_core', fm.BOX_FB), ('eta', fm.BOX_ETA)):
            v = blobs[key]
            g = np.isfinite(v)
            if not g.any():
                continue
            q = np.percentile(v[g], [1, 50, 95, 99])
            span = box[1] - box[0]
            near_lo = float(np.mean(v[g] < box[0] + 0.05 * span))
            near_hi = float(np.mean(v[g] > box[1] - 0.05 * span))
            box_occ[key] = dict(
                p1=float(q[0]), p50=float(q[1]), p95=float(q[2]),
                p99=float(q[3]), vmin=float(np.nanmin(v[g])),
                vmax=float(np.nanmax(v[g])),
                frac_near_floor=near_lo, frac_near_ceiling=near_hi)
            # The min and max are extreme order statistics over a correlated
            # chain and move between runs even at fixed seed if anything else
            # changes. Quote the percentiles, not the extrema.
            print(f'  {key:<8} p1/p50/p95/p99 = {q[0]:.4f} / {q[1]:.4f} / '
                  f'{q[2]:.4f} / {q[3]:.4f}   '
                  f'[min {np.nanmin(v[g]):.4f}, max {np.nanmax(v[g]):.4f}]')
            print(f'  {"":<8} library box {box}; '
                  f'{100 * near_lo:.2f}% within 5% of the floor, '
                  f'{100 * near_hi:.2f}% within 5% of the ceiling')
        mc = blobs['mass_closure']
        gm = np.isfinite(mc)
        if gm.any():
            print(f'  mass closure f_rho f_r^3 in '
                  f'[{np.nanmin(mc[gm]):.4f}, {np.nanmax(mc[gm]):.4f}]  '
                  f'(1.0 is exact two-scalar reconstruction)')
        n_out = int(np.nansum(blobs['eta_outer_extrap'] > 0.5))
        print(f'  outer Plummer match beyond R_max in {n_out}/{len(flat)} samples')
        lw = blobs['ln_W_msol']
        gl = np.isfinite(lw)
        if gl.any():
            print(f'  ln W(M_sol,0 | m22) spans '
                  f'[{np.nanmin(lw[gl]):.3f}, {np.nanmax(lw[gl]):.3f}] over the '
                  f'posterior; spread {np.nanmax(lw[gl]) - np.nanmin(lw[gl]):.3f}')
            print('    That spread is the m22-dependent prior volume left in the '
                  'marginal\n'
                  '    when --normalize-msol-prior is off. Reweight by exp(-ln W) '
                  'to remove it.')

        # r200/M200/c200/V200 recomputed post hoc, not inside the chain
        if fm.HALO_MODE == 'piecewise':
            sub = rng.choice(len(flat), size=min(800, len(flat)), replace=False)
            i_m, i_M = ctx.names.index('log10_m22'), ctx.names.index('log10_Msol0')
            i_a, i_rn = ctx.names.index('alpha'), ctx.names.index('log10_rn')
            rows = []
            for j in sub:
                m22 = 10.0 ** flat[j, i_m]
                rc0 = fm.rc0_from_Msol(10.0 ** flat[j, i_M], m22)
                rhoc0 = fm.rhoc0_from_rc0(rc0, m22)
                rc = blobs['f_r'][j] * rc0
                rhoc = blobs['f_rho'][j] * rhoc0
                rows.append(fm.derive_halo_scalars(rc, rhoc, flat[j, i_a],
                                                   10.0 ** flat[j, i_rn]))
            rows = np.array(rows, float)
            print('\n  derived halo scalars over 800 posterior draws '
                  '(16/50/84 percentiles):')
            for name, col in zip(('r200_kpc', 'M200', 'c200', 'V200'), rows.T):
                g = np.isfinite(col)
                if g.sum() == 0:
                    print(f'    {name:<9} no finite root in [1, 3000] kpc')
                    derived[name] = None
                    continue
                q = np.percentile(col[g], [16, 50, 84])
                derived[name] = [float(x) for x in q]
                print(f'    {name:<9} {q[0]:>12.4g} {q[1]:>12.4g} {q[2]:>12.4g}'
                      f'   ({g.sum()}/{len(col)} finite)')

    # ---- outputs ----------------------------------------------------
    np.savez_compressed(
        os.path.join(args.outdir, f'chain_{tag}.npz'),
        chain=sampler.get_chain(), log_prob=sampler.get_log_prob(),
        flat=flat, flat_log_prob=logp, names=np.array(ctx.names),
        **{f'blob_{k}': v for k, v in blobs.items()})

    overlay_info = None
    figure_traces(sampler.get_chain(), ctx.names,
                  os.path.join(args.outdir, f'traces_{tag}.png'))
    figure_corner(flat, ctx.names, os.path.join(args.outdir, f'corner_{tag}.png'))
    if not args.prior_only:
        overlay_info = figure_overlay(
            ctx, flat, logp, os.path.join(args.outdir, f'overlay_{tag}.png'),
            np.random.default_rng(args.seed + 3))
        figure_map_domain(blobs, os.path.join(args.outdir, f'mapbox_{tag}.png'),
                          f'{gal.name}: posterior map descriptors')
        figure_closure(blobs, os.path.join(args.outdir, f'closure_{tag}.png'))

    with open(os.path.join(args.outdir, f'summary_{tag}.json'), 'w') as fh:
        json.dump(dict(
            galaxy=gal.name, mode=args.mode, halo_mode=fm.HALO_MODE,
            inner_extrap=fm.INNER_EXTRAP,
            require_measured_eta=bool(fm.REQUIRE_MEASURED_ETA),
            prior_only=bool(args.prior_only),
            normalize_msol_prior=bool(args.normalize_msol_prior),
            fast_map=not args.no_fast_map,
            n_points=ctx.n_points, n_free=ctx.ndim, names=ctx.names,
            fixed=ctx.fixed, fit_bulge=ctx.fit_bulge,
            D0=ctx.D0, eD0=ctx.eD0, inc0=ctx.inc0, einc0=ctx.einc0,
            walkers=nwalkers, burn=args.burn, steps=args.steps,
            moves=args.moves,
            floor_kms=args.floor_kms, floor_frac=args.floor_frac,
            acceptance=acc, acceptance_ok=bool(acc_ok),
            tau=[float(t) for t in tau], tau_max=float(tau_max),
            best_logp=None if not np.isfinite(best_lp) else float(best_lp),
            summary=summary, derived=derived, box_occupancy=box_occ,
            best_fit=overlay_info,
            seed=args.seed, wall_seconds=wall,
        ), fh, indent=2)

    print(f'\n  outputs in {os.path.abspath(args.outdir)}\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())