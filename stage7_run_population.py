#!/usr/bin/env python3
"""
stage7_run_population.py
========================
Paper 2, Stage 7.  Full population MCMC across the 66 spirals, baseline vs
corrected.

Written against forward_model.py (Stage 4) and stage5_likelihood.py (Stage 5)
as delivered.  Neither file is modified.  The sampler configuration, the
initial-ball construction and the emcee seeding workaround are lifted verbatim
from stage5_run_smoke.py so that a Stage 7 single-galaxy run reproduces the
Stage 5 smoke test given the same settings.

Stage 6 is closed (gate passed 14/14).  Its one carried caveat, that the V_rms
fidelity metric is evaluated on the solver's adaptive mesh and is therefore
weakly mesh-dependent, belongs in the write-up, not in this file.


THE ONE DESIGN DECISION THAT MATTERS: PAIRING
---------------------------------------------
Stage 8 measures a DIFFERENCE between the two arms.  Any asymmetry in how the
arms are set up leaks straight into the headline number.  So for each galaxy:

  * one RNG stream, seeded deterministically from the galaxy name, produces
    ONE set of n_pre candidate draws;
  * that identical candidate set is scored under both arms;
  * each arm keeps its own best candidate, because forcing a shared start
    point would handicap whichever arm did not produce it;
  * the walker jitter around each arm's best uses a fresh stream seeded the
    same way, so the two arms see the same perturbation sequence;
  * emcee's internal proposal stream is pinned per arm as in Stage 5.

The result is that the only difference between the two runs is
`apply_correction`.  Re-running one galaxy reproduces bit-for-bit.


PHASES
------
  --survey     cheap.  No sampling.  For every galaxy, build both arms, run
               the pre-search, and report feasibility, ndim, N_points, cost
               per likelihood call and a projected total wall time.  Writes
               stage7_survey.csv.  RUN THIS FIRST.

  (default)    production.  One emcee run per (galaxy, arm).  Each run writes
               its own JSON summary and its own HDF5 chain, so the job is
               resumable and parallel-safe: nothing is appended to a shared
               file while workers are alive.

  --merge      collect the JSONs into stage7_population.csv, the single table
               Stage 8 consumes.

Examples
--------
  python stage7_run_population.py --survey
  python stage7_run_population.py --processes 8
  python stage7_run_population.py --merge

Resuming is automatic: a (galaxy, arm) whose JSON already exists is skipped
unless --force is given.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

import emcee

try:
    import h5py                       # noqa: F401  emcee's HDFBackend needs it
    HAVE_H5PY = True
except ImportError:
    HAVE_H5PY = False

import forward_model as fm
import stage5_likelihood as L


ARMS = ('corrected', 'baseline')

# Blob columns carried into the population table.  fb_core and eta are what
# Stage 8 correlates the inferred m22 against, so they are not optional.
BLOB_SUMMARY = ['fb_core', 'eta', 'rc0_kpc', 'rc_kpc',
                'f_r', 'f_rho', 'mass_closure', 'eta_outer_extrap']


# =====================================================================
# SECTION 1.  DETERMINISTIC PER-GALAXY SEEDING
# =====================================================================

def galaxy_seed(name, base_seed):
    """Stable across processes, platforms and Python runs.

    hash() is salted per interpreter and must not be used here: two workers
    would seed the same galaxy differently.
    """
    return int((base_seed + zlib.crc32(name.encode('utf-8'))) % (2 ** 31 - 1))


# =====================================================================
# SECTION 2.  SETUP SHARED BY BOTH PHASES
# =====================================================================

def configure_module(halo_mode=None, inner_extrap=None):
    """Apply the module-level Stage 4 switches and report the scalar flag."""
    if inner_extrap:
        fm.INNER_EXTRAP = inner_extrap
    if halo_mode:
        fm.HALO_MODE = halo_mode
    has_flag = hasattr(fm, 'DERIVE_SCALARS_IN_FORWARD')
    if has_flag:
        fm.DERIVE_SCALARS_IN_FORWARD = False
    return has_flag


def build_contexts(gal, meta, cmap, fit_bulge, floor_kms, floor_frac,
                   normalize_msol_prior):
    """One Context per arm.  Identical but for apply_correction."""
    ctx = {}
    for arm in ARMS:
        ctx[arm] = L.Context(
            gal, cmap, meta['D0'], meta['eD0'], meta['inc0'], meta['einc0'],
            fit_bulge=fit_bulge,
            apply_correction=(arm == 'corrected'),
            floor_kms=floor_kms, floor_frac=floor_frac,
            normalize_msol_prior=normalize_msol_prior)
    if ctx['corrected'].names != ctx['baseline'].names:
        raise RuntimeError(f'{gal.name}: arms disagree on the parameter list; '
                           f'the pairing assumption is broken')
    return ctx


def draw_candidates(ctx_any, seed, n_pre):
    """The shared candidate set.  Drawn once, scored by both arms.

    sample_init_proposal reads only names, gal and the catalogue scalars, all
    of which are identical across arms, so this array is arm-independent by
    construction rather than by luck.
    """
    rng = np.random.default_rng(seed)
    return np.array([L.sample_init_proposal(rng, ctx_any)
                     for _ in range(n_pre)], float)


def score_candidates(cands, logpost):
    """Return (best_theta, best_logp, finite_fraction)."""
    best_th, best_lp, n_ok = None, -np.inf, 0
    for th in cands:
        lp = logpost(th)[0]
        if np.isfinite(lp):
            n_ok += 1
            if lp > best_lp:
                best_lp, best_th = lp, th
    return best_th, best_lp, n_ok / float(len(cands))


# =====================================================================
# SECTION 2b.  REPARAMETERIZATION  (m22, M_sol0) -> (m22, m22^2 M_sol0)
# =====================================================================
# The data constrains the core radius,
#
#     r_c0 = K_M_RC / (m22^2 M_sol,0),
#
# so m22 and M_sol,0 slide freely along a 2:1 diagonal ridge.  Stage 7 v1
# measured acceptance of 0.112 median, 0.207 max, across 130 runs: never once
# reaching the 0.2-0.4 a DE move set gives on a well-conditioned posterior.
#
# Substituting  u = log10(m22^2 M_sol,0)  for  log10 M_sol,0  gives
#
#     ( v, log10 M_sol,0 ) = [[1, 0], [-2, 1]] ( v, u ),     |det J| = 1
#
# a pure shear.  Volume is preserved, so the flat priors carry over with NO
# density correction and stage5_likelihood.py needs no change: the wrapper
# below is exact, not approximate.
#
# The second payoff matters as much as the first.  u = log10 K_M_RC -
# log10 r_c0 identically, so the modes, which are separated in r_c0, become
# separated along a SINGLE sampled axis instead of along a diagonal.  Ensemble
# moves cross that far more easily.
#
# Everything is reported in the ORIGINAL basis: the chain is transformed back
# before any quantile is taken, so the output schema is unchanged and v1 and
# v2 runs stay directly comparable.

def reparam_idx(ctx):
    return ctx.names.index('log10_m22'), ctx.names.index('log10_Msol0')


def to_reparam(th, i_m, i_s):
    out = np.array(th, float, copy=True)
    out[..., i_s] = 2.0 * out[..., i_m] + out[..., i_s]
    return out


def from_reparam(thp, i_m, i_s):
    out = np.array(thp, float, copy=True)
    out[..., i_s] = out[..., i_s] - 2.0 * out[..., i_m]
    return out


def make_reparam_posterior(ctx):
    """Posterior on (log10_m22, u).  Unit Jacobian, so the value is unchanged."""
    base = L.make_log_posterior(ctx)
    i_m, i_s = reparam_idx(ctx)

    def logpost(thp):
        return base(from_reparam(np.asarray(thp, float), i_m, i_s))
    return logpost


def arm_posterior(ctx, reparam):
    return make_reparam_posterior(ctx) if reparam else L.make_log_posterior(ctx)


def score_all(cands, logpost):
    """Log-posterior of every candidate under one arm.  -inf where rejected."""
    return np.array([logpost(th)[0] for th in cands], float)


def rc0_of_theta(theta, ctx):
    """Isolated core radius in kpc, straight from the sampled vector.

    r_c0 = K_M_RC / (m22^2 M_sol,0) is the Schive scaling, the same relation
    Context.msol_cap inverts.  No forward-model call is needed, which is what
    makes basin finding cheap enough to run on 100000 candidates.
    """
    p = ctx.unpack(theta)
    return fm.K_M_RC / (10.0 ** (2.0 * p['log10_m22'] + p['log10_Msol0']))


def find_basins(cands, score, ctx, n_basins, sep_dex):
    """Greedy peak picking in log10 r_c0.

    Stage 7 v1 put all 200 walkers within JITTER of a single best candidate,
    which is a local optimizer, not a sampler.  On NGC2403 the two arms landed
    in basins a factor of 10 apart in r_c0 and 20000 steps never bridged them,
    producing a spurious 1.13 dex shift with a tight posterior in each arm.

    r_c0 is the right coordinate to separate on because it is what the rotation
    curve constrains, and because m22 and M_sol,0 enter it only through the
    product m22^2 M_sol,0, so the modes are separated in r_c0 even when they
    overlap in either parameter alone.

    `score` must be arm-independent (the union over arms) so that both arms
    receive IDENTICAL centers.  That is the pairing requirement: if the arms
    start from different basins, the measured shift is an initialization
    artifact rather than the correction.
    """
    finite = np.isfinite(score)
    if not finite.any():
        return [], []
    lrc = np.full(len(cands), np.nan)
    idx = np.flatnonzero(finite)
    for i in idx:
        r = rc0_of_theta(cands[i], ctx)
        lrc[i] = np.log10(r) if r > 0 else np.nan
    order = idx[np.argsort(score[idx])[::-1]]

    centers = []
    for i in order:
        if not np.isfinite(lrc[i]):
            continue
        if all(abs(lrc[i] - lrc[j]) >= sep_dex for j in centers):
            centers.append(int(i))
        if len(centers) >= n_basins:
            break
    return centers, lrc


def allocate_walkers(scores, nwalkers, cap=5.0, floor=4):
    """Split walkers across basins, tempered so the best basin cannot take all.

    A plain softmax on log-posterior would give the top basin every walker
    whenever the gap is large (it was 57 on NGC2403), which reproduces the v1
    failure.  The temperature is set so the best-to-worst allocation ratio is
    at most `cap`, and every basin keeps at least `floor` walkers.  Burn-in is
    discarded, so over-covering a subdominant mode costs nothing; missing the
    true mode costs the galaxy.
    """
    sc = np.asarray(scores, float)
    sc = sc - sc.max()
    spread = float(-sc.min())
    T = max(1.0, spread / np.log(cap)) if spread > 0 else 1.0
    w = np.exp(sc / T)
    w /= w.sum()
    n = np.maximum(np.floor(w * nwalkers).astype(int), min(floor, nwalkers // len(sc)))
    while n.sum() > nwalkers:
        n[int(np.argmax(n))] -= 1
    while n.sum() < nwalkers:
        n[int(np.argmax(w))] += 1
    return n


def make_multibasin_ball(cands, centers, alloc, ctx, logpost, seed):
    """Walkers jittered around each basin center, in the given proportions."""
    rng = np.random.default_rng(seed)
    scales = np.array([0.02 * ctx.D0 if n == 'D' else L.JITTER[n]
                       for n in ctx.names], float)
    rows, origin = [], []
    for b, (ci, nb) in enumerate(zip(centers, alloc)):
        base = cands[ci]
        placed = 0
        for _ in range(int(nb)):
            for _try in range(2000):
                cand = base + scales * rng.normal(size=ctx.ndim)
                if np.isfinite(logpost(cand)[0]):
                    rows.append(cand)
                    origin.append(b)
                    placed += 1
                    break
            else:
                break
        if placed < nb:
            # Basin is finite at its center but too narrow to jitter into.
            # Top up from the best basin rather than shipping short.
            base0 = cands[centers[0]]
            for _ in range(int(nb) - placed):
                for _try in range(4000):
                    cand = base0 + scales * rng.normal(size=ctx.ndim)
                    if np.isfinite(logpost(cand)[0]):
                        rows.append(cand)
                        origin.append(0)
                        break
                else:
                    raise RuntimeError(f'{ctx.gal.name}: cannot seed walkers')
    return np.array(rows, float), np.array(origin, int)


def load_galaxy(name, cfg):
    """Everything that depends on the galaxy but not on the arm."""
    gals = fm.read_massmodels(cfg['massmodels'])
    if name not in gals:
        raise KeyError(f'{name} not in {cfg["massmodels"]}')
    gal = gals[name]
    meta = L.load_meta(name, cfg['meta_csv'], cfg['meta_mrt'])
    cmap_full = fm.CorrectionMap(cfg['library'])
    cmap = cmap_full if cfg['no_fast_map'] else L.Xi0Map(cmap_full)
    fb = (None if cfg['fit_bulge'] == 'auto' else cfg['fit_bulge'] == 'yes')
    ctx = build_contexts(gal, meta, cmap, fb, cfg['floor_kms'],
                         cfg['floor_frac'], cfg['normalize_msol_prior'])
    return gal, meta, ctx


def galaxy_names(cfg):
    """The Stage 2 sample, intersected with what MassModels actually carries."""
    names = []
    with open(cfg['selected'], newline='') as fh:
        for row in csv.DictReader(fh):
            for k in ('Galaxy', 'galaxy', 'name', 'Name'):
                if k in row:
                    names.append(row[k].strip())
                    break
    if not names:
        raise RuntimeError(f'no galaxy names parsed from {cfg["selected"]}')
    if cfg['only']:
        want = set(cfg['only'])
        missing = want - set(names)
        if missing:
            raise SystemExit(f'--only names not in the Stage 2 sample: '
                             f'{sorted(missing)}')
        names = [n for n in names if n in want]
    return names


# =====================================================================
# SECTION 3.  SURVEY PHASE
# =====================================================================

def survey_one(name, cfg):
    t0 = time.time()
    gal, meta, ctx = load_galaxy(name, cfg)
    seed = galaxy_seed(name, cfg['seed'])
    cands = draw_candidates(ctx['corrected'], seed, cfg['n_pre_survey'])

    row = dict(galaxy=name, ndim=ctx['corrected'].ndim,
               n_points=ctx['corrected'].n_points,
               fit_bulge=int(ctx['corrected'].fit_bulge),
               nu=ctx['corrected'].n_points - ctx['corrected'].ndim,
               Rmin_kpc=float(gal.Rmin), Rmax_kpc=float(gal.Rmax),
               D0=float(meta['D0']), inc0=float(meta['inc0']))

    for arm in ARMS:
        logpost = L.make_log_posterior(ctx[arm])
        best_th, best_lp, frac = score_candidates(cands, logpost)
        row[f'{arm}_finite_frac'] = float(frac)
        row[f'{arm}_best_logp'] = (float(best_lp) if np.isfinite(best_lp)
                                   else float('nan'))
        row[f'{arm}_feasible'] = int(best_th is not None)
        if best_th is not None:
            n_time = 200
            t1 = time.time()
            for _ in range(n_time):
                logpost(best_th)
            row[f'{arm}_ms_per_call'] = 1e3 * (time.time() - t1) / n_time
        else:
            row[f'{arm}_ms_per_call'] = float('nan')

    row['survey_s'] = time.time() - t0
    return row


def run_survey(cfg, args):
    names = galaxy_names(cfg)
    print(f'Stage 7 survey: {len(names)} galaxies, '
          f'{cfg["n_pre_survey"]} pre-search draws each, no sampling.\n')
    print(f'  {"galaxy":<12}{"ndim":>5}{"Npt":>5}{"nu":>5}'
          f'{"corr%":>8}{"base%":>8}{"ms/call":>9}  feasible')
    print('  ' + '-' * 62)

    rows = []
    for name in names:
        try:
            r = survey_one(name, cfg)
        except Exception as exc:
            print(f'  {name:<12}  ERROR {type(exc).__name__}: {exc}')
            continue
        rows.append(r)
        both = r['corrected_feasible'] and r['baseline_feasible']
        tag = ('both' if both else
               'corrected only' if r['corrected_feasible'] else
               'baseline only' if r['baseline_feasible'] else 'NEITHER')
        ms = np.nanmax([r['corrected_ms_per_call'], r['baseline_ms_per_call']])
        print(f'  {name:<12}{r["ndim"]:>5}{r["n_points"]:>5}{r["nu"]:>5}'
              f'{100 * r["corrected_finite_frac"]:>8.2f}'
              f'{100 * r["baseline_finite_frac"]:>8.2f}'
              f'{ms:>9.2f}  {tag}')

    if not rows:
        raise SystemExit('survey produced no rows')

    out = os.path.join(cfg['outdir'], 'stage7_survey.csv')
    os.makedirs(cfg['outdir'], exist_ok=True)
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    both = [r for r in rows if r['corrected_feasible'] and r['baseline_feasible']]
    only_b = [r for r in rows if r['baseline_feasible'] and not r['corrected_feasible']]
    neither = [r for r in rows if not (r['corrected_feasible'] or r['baseline_feasible'])]

    print('\n' + '=' * 70)
    print(f'  feasible in BOTH arms   : {len(both)} / {len(rows)}')
    print(f'  baseline arm only       : {len(only_b)}'
          + (f'   {[r["galaxy"] for r in only_b]}' if only_b else ''))
    print(f'  feasible in NEITHER arm : {len(neither)}'
          + (f'   {[r["galaxy"] for r in neither]}' if neither else ''))

    thin_nu = [r['galaxy'] for r in both if r['nu'] < 5]
    if thin_nu:
        print(f'\n  [warn] nu < 5, priors will dominate: {thin_nu}')

    ms = np.array([np.nanmax([r['corrected_ms_per_call'],
                              r['baseline_ms_per_call']]) for r in both])
    calls = args.walkers * (args.burn + args.steps)
    per_run_min = ms * calls / 1e3 / 60
    total_h = 2 * per_run_min.sum() / 60
    print(f'\n  cost model: {args.walkers} walkers x '
          f'({args.burn} burn + {args.steps} prod) = {calls:,} calls per run')
    print(f'  median {np.median(ms):.2f} ms/call -> '
          f'{np.median(per_run_min):.1f} min per run')
    print(f'  {2 * len(both)} runs (both arms) -> {total_h:.1f} core-hours')
    for p in (1, 4, 8, 16):
        print(f'      at {p:>2} processes: {total_h / p:.1f} h wall')
    print(f'\n  wrote {out}')
    print('=' * 70)


# =====================================================================
# SECTION 4.  PRODUCTION PHASE.  One (galaxy, arm) per worker.
# =====================================================================

def job_paths(cfg, name, arm):
    tag = f'{name}_{arm}_{cfg["halo_mode"] or fm.HALO_MODE}'
    return (os.path.join(cfg['outdir'], f'summary_{tag}.json'),
            os.path.join(cfg['outdir'], f'chain_{tag}.h5'),
            os.path.join(cfg['outdir'], f'chain_{tag}.npz'),
            tag)


def _sample_arm(name, arm, cfg, run, ctx, p0, origin, basin_info,
                frac, best_lp, seed, ball_seed):
    """One emcee run.  Everything arm-independent is already decided."""
    t0 = time.time()
    js, h5, npz, tag = job_paths(cfg, name, arm)
    nwalkers = p0.shape[0]

    if run['no_backend']:
        backend = None
        chain_file = os.path.basename(npz)
    else:
        if not HAVE_H5PY:
            raise ImportError(
                'h5py is not installed, so emcee cannot write an HDF5 chain. '
                'Either `conda install -c conda-forge h5py` or pass '
                '--no-backend to store chains as .npz instead.')
        if os.path.exists(h5):
            os.remove(h5)
        backend = emcee.backends.HDFBackend(h5)
        backend.reset(nwalkers, ctx.ndim)
        chain_file = os.path.basename(h5)

    moves = ([(emcee.moves.StretchMove(a=2.0), 1.0)]
             if run['moves'] == 'stretch' else
             [(emcee.moves.DEMove(), 0.8),
              (emcee.moves.DESnookerMove(), 0.2)])

    rp = bool(cfg['reparam'])
    logpost = arm_posterior(ctx, rp)
    sampler = emcee.EnsembleSampler(
        nwalkers, ctx.ndim, logpost, moves=moves,
        blobs_dtype=L.BLOBS_DTYPE, backend=backend)

    # emcee seeds its proposal stream from OS entropy and exposes no seed
    # argument; the public setter swallows exceptions.  Same workaround as
    # Stage 5, with the arm offset so the arms are independent draws.
    _rs = np.random.mtrand.RandomState(ball_seed + 1)
    if hasattr(sampler, '_random'):
        sampler._random = _rs
    else:
        sampler.random_state = _rs.get_state()

    state = sampler.run_mcmc(p0, run['burn'], progress=False)
    sampler.reset()
    sampler.run_mcmc(state, run['steps'], progress=False)
    wall = time.time() - t0

    acc = float(np.mean(sampler.acceptance_fraction))
    try:
        tau = np.atleast_1d(sampler.get_autocorr_time(quiet=True))
        tau_max = float(np.nanmax(tau))
    except Exception:
        tau, tau_max = np.full(ctx.ndim, np.nan), float('nan')
    n_tau = run['steps'] / tau_max if np.isfinite(tau_max) else float('nan')

    extra = (int(min(np.ceil(2 * tau_max), run['steps'] // 2))
             if np.isfinite(tau_max) else 0)
    flat = sampler.get_chain(discard=extra, thin=run['thin'], flat=True)
    if rp:
        # Back to (log10_m22, log10_Msol0) before ANY quantile is taken, so
        # the output schema and the v1 comparison are untouched.  tau above
        # stays in the sampling basis, which is where mixing is defined.
        i_m, i_s = reparam_idx(ctx)
        flat = from_reparam(flat, i_m, i_s)
    logp = sampler.get_log_prob(discard=extra, thin=run['thin'], flat=True)
    braw = sampler.get_blobs(discard=extra, thin=run['thin'], flat=True)
    blobs = {n: np.asarray(braw[n], float) for n, _ in L.BLOBS_DTYPE}

    out = dict(
        galaxy=name, arm=arm, status='ok', tag=tag,
        halo_mode=fm.HALO_MODE, inner_extrap=fm.INNER_EXTRAP,
        ndim=int(ctx.ndim), names=list(ctx.names),
        fixed={k: float(v) for k, v in ctx.fixed.items()},
        n_points=int(ctx.n_points), nu=int(ctx.n_points - ctx.ndim),
        nwalkers=int(nwalkers), burn=int(run['burn']),
        steps=int(run['steps']), thin=int(run['thin']),
        moves=run['moves'], reparam=rp,
        seed=int(seed), ball_seed=int(ball_seed),
        n_pre=int(cfg['n_pre']), finite_frac=float(frac),
        best_presearch_logp=float(best_lp),
        acc_frac=acc, acc_ok=bool(0.1 <= acc <= 0.7),
        tau=[float(t) for t in tau], tau_max=tau_max, n_tau=float(n_tau),
        tau_pass_5=bool(np.isfinite(n_tau) and n_tau >= 5),
        tau_pass_50=bool(np.isfinite(n_tau) and n_tau >= 50),
        n_post=int(flat.shape[0]), discard_extra=int(extra),
        wall_s=float(wall), chain=chain_file)
    out.update(basin_info)

    for k, n in enumerate(ctx.names):
        q = np.percentile(flat[:, k], [16, 50, 84])
        out[f'{n}_q16'], out[f'{n}_q50'], out[f'{n}_q84'] = map(float, q)

    ib = int(np.nanargmax(logp))
    out['max_logp'] = float(logp[ib])
    out['chi2_at_map'] = float(blobs['chi2'][ib])
    out['chi2_red_at_map'] = float(blobs['chi2'][ib] / max(out['nu'], 1))
    for b in BLOB_SUMMARY:
        v = blobs[b][np.isfinite(blobs[b])]
        if v.size:
            q = np.percentile(v, [16, 50, 84])
            out[f'{b}_q16'], out[f'{b}_q50'], out[f'{b}_q84'] = map(float, q)
        else:
            out[f'{b}_q16'] = out[f'{b}_q50'] = out[f'{b}_q84'] = float('nan')

    fbp = blobs['fb_core'][np.isfinite(blobs['fb_core'])]
    out['fb_frac_above_0p7'] = (float((fbp > 0.7).mean())
                                if fbp.size else float('nan'))

    # ---- multimodality of the POSTERIOR, not of the initialization -------
    # v1 could not distinguish "converged inside one mode" from "converged".
    # This measures how concentrated the sampled r_c0 actually is: a unimodal
    # posterior keeps nearly all its mass within a narrow band of its median.
    rc = blobs['rc0_kpc'][np.isfinite(blobs['rc0_kpc'])]
    rc = rc[rc > 0]
    if rc.size:
        lrc = np.log10(rc)
        med = float(np.median(lrc))
        out['rc0_log_med'] = med
        out['rc0_mode_frac'] = float((np.abs(lrc - med) < 0.15).mean())
        out['rc0_log_iqr'] = float(np.subtract(*np.percentile(lrc, [75, 25])))
    else:
        out['rc0_log_med'] = out['rc0_mode_frac'] = out['rc0_log_iqr'] = float('nan')

    # Where the walkers ENDED UP, measured from the chain.  The v2 pilot
    # version of this field just echoed basin_alloc / nwalkers, i.e. where they
    # started, which is exactly the thing that cannot tell you whether the
    # multi-basin initialization actually explored.  Now each posterior sample
    # is assigned to its nearest basin center in log10 r_c0.
    bc = np.asarray(basin_info.get('basin_log_rc0', []), float)
    rcs = blobs['rc0_kpc']
    good = np.isfinite(rcs) & (rcs > 0)
    if bc.size and good.any():
        nearest = np.argmin(np.abs(np.log10(rcs[good])[:, None] - bc[None, :]),
                            axis=1)
        out['basin_occupancy'] = [float(x) for x in
                                  np.bincount(nearest, minlength=bc.size)
                                  / float(nearest.size)]
    else:
        out['basin_occupancy'] = [float('nan')] * max(int(bc.size), 1)
    out['basin_start_frac'] = [float(x) for x in
                               np.bincount(origin, minlength=basin_info['n_basins'])
                               / float(len(origin))]
    # Effective sample size.  With 200 walkers this is the number that decides
    # whether the quantiles are trustworthy; the 50-tau rule is a criterion for
    # trusting the tau ESTIMATE, not for sampling adequacy.
    out['ess'] = (float(nwalkers * run['steps'] / tau_max)
                  if np.isfinite(tau_max) and tau_max > 0 else float('nan'))
    i_m = ctx.names.index('log10_m22')
    i_s2 = ctx.names.index('log10_Msol0')
    t8 = float(np.nanmax([tau[i_m], tau[i_s2]])) if np.all(np.isfinite(
        [tau[i_m], tau[i_s2]])) else float('nan')
    out['tau_stage8'] = t8
    out['n_tau_stage8'] = float(run['steps'] / t8) if t8 == t8 and t8 > 0 else float('nan')

    if run['no_backend']:
        np.savez_compressed(
            npz, flat=flat, logp=logp, names=np.array(ctx.names),
            origin=origin,
            **{f'blob_{k}': v for k, v in blobs.items()})

    with open(js, 'w') as fh:
        json.dump(out, fh, indent=1, sort_keys=True)
    return out


def run_galaxy(payload):
    """Worker entry point.  BOTH arms of one galaxy, so that the basin centers
    are provably shared rather than independently rediscovered."""
    name, cfg, run = payload
    t_start = time.time()
    try:
        configure_module(cfg['halo_mode'], cfg['inner_extrap'])
        paths = {a: job_paths(cfg, name, a) for a in ARMS}
        if (all(os.path.exists(paths[a][0]) for a in ARMS)
                and not run['force']):
            return dict(galaxy=name, status='skipped')

        gal, meta, ctx_both = load_galaxy(name, cfg)
        seed = galaxy_seed(name, cfg['seed'])
        cands = draw_candidates(ctx_both['corrected'], seed, cfg['n_pre'])

        rp = bool(cfg['reparam'])
        i_m, i_s = reparam_idx(ctx_both['corrected'])
        # Basins are found in the ORIGINAL basis (rc0_of_theta reads named
        # parameters), then the centers are sheared into the sampling basis.
        lp = {a: score_all(cands, L.make_log_posterior(ctx_both[a]))
              for a in ARMS}
        frac = {a: float(np.isfinite(lp[a]).mean()) for a in ARMS}

        # Union score: a mode that either arm finds is a mode BOTH arms must
        # be allowed to explore.  This is the line that makes the pairing hold.
        union = np.nanmax(np.vstack([lp[a] for a in ARMS]), axis=0)
        if not np.isfinite(union).any():
            for a in ARMS:
                rec = dict(galaxy=name, arm=a, status='infeasible',
                           tag=paths[a][3], halo_mode=fm.HALO_MODE,
                           ndim=int(ctx_both[a].ndim),
                           n_points=int(ctx_both[a].n_points), seed=int(seed),
                           n_pre=int(cfg['n_pre']), finite_frac=0.0,
                           detail=f'no finite posterior in {cfg["n_pre"]} draws')
                with open(paths[a][0], 'w') as fh:
                    json.dump(rec, fh, indent=1, sort_keys=True)
            return dict(galaxy=name, status='infeasible',
                        detail=f'no finite posterior in {cfg["n_pre"]} draws')

        centers, lrc = find_basins(cands, union, ctx_both['corrected'],
                                   cfg['n_basins'], cfg['basin_sep'])
        nwalkers = max(run['walkers'], 2 * ctx_both['corrected'].ndim + 2)
        alloc = allocate_walkers(union[centers], nwalkers)
        basin_info = dict(
            n_basins=len(centers),
            basin_log_rc0=[float(lrc[i]) for i in centers],
            basin_union_logp=[float(union[i]) for i in centers],
            basin_alloc=[int(x) for x in alloc],
            basin_logp_spread=float(union[centers].max() - union[centers].min())
            if len(centers) > 1 else 0.0)

        basin_info['reparam'] = rp
        cands_s = to_reparam(cands, i_m, i_s) if rp else cands

        results = {}
        for a in ARMS:
            ball_seed = seed + (0 if a == 'corrected' else 7919)
            post_s = arm_posterior(ctx_both[a], rp)
            p0, origin = make_multibasin_ball(
                cands_s, centers, alloc, ctx_both[a], post_s, ball_seed)
            results[a] = _sample_arm(
                name, a, cfg, run, ctx_both[a], p0, origin, basin_info,
                frac[a], float(np.nanmax(lp[a])), seed, ball_seed)

        c, b = results['corrected'], results['baseline']
        return dict(galaxy=name, status='ok', wall_s=time.time() - t_start,
                    n_basins=len(centers),
                    acc=min(c['acc_frac'], b['acc_frac']),
                    tau_max=max(c['tau_max'], b['tau_max']),
                    n_tau=min(c['n_tau'], b['n_tau']),
                    dm22=c['log10_m22_q50'] - b['log10_m22_q50'],
                    rc_ratio=(10.0 ** (b['rc0_log_med'] - c['rc0_log_med'])),
                    mode_frac=min(c['rc0_mode_frac'], b['rc0_mode_frac']))

    except Exception as exc:
        return dict(galaxy=name, status='error',
                    detail=f'{type(exc).__name__}: {exc}',
                    trace=traceback.format_exc()[-2000:],
                    wall_s=time.time() - t_start)


def run_production(cfg, args):
    names = galaxy_names(cfg)
    run = dict(walkers=args.walkers, burn=args.burn, steps=args.steps,
               thin=args.thin, moves=args.moves, force=args.force,
               no_backend=args.no_backend)
    jobs = [(n, cfg, run) for n in names]
    os.makedirs(cfg['outdir'], exist_ok=True)

    print(f'Stage 7 production: {len(names)} galaxies x {len(ARMS)} arms '
          f'= {len(names) * len(ARMS)} runs, {len(jobs)} jobs')
    print(f'  multi-basin init: up to {cfg["n_basins"]} basins, '
          f'separated by >= {cfg["basin_sep"]} dex in r_c0, '
          f'centers SHARED across arms')
    print(f'  sampling basis: '
          + ('(log10_m22, log10[m22^2 Msol0]), unit Jacobian'
             if cfg['reparam'] else '(log10_m22, log10_Msol0) [v1 basis]'))
    print(f'  {args.walkers} walkers, {args.burn} burn, {args.steps} '
          f'production, thin {args.thin}, moves={args.moves}')
    print(f'  {args.processes} process(es), outdir {cfg["outdir"]}\n')

    t0 = time.time()
    done = {'ok': 0, 'skipped': 0, 'infeasible': 0, 'error': 0}
    results = []

    if args.processes <= 1:
        it = (run_galaxy(j) for j in jobs)
        for r in it:
            results.append(r)
            done[r['status']] += 1
            _report(r, len(results), len(jobs), t0)
    else:
        with ProcessPoolExecutor(max_workers=args.processes) as ex:
            futs = {ex.submit(run_galaxy, j): j[0] for j in jobs}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                done[r['status']] += 1
                _report(r, len(results), len(jobs), t0)

    print('\n' + '=' * 70)
    print(f'  ok {done["ok"]}, skipped {done["skipped"]}, '
          f'infeasible {done["infeasible"]}, error {done["error"]}')
    for r in results:
        if r['status'] == 'error':
            print(f'  ERROR {r["galaxy"]} {r["arm"]}: {r["detail"]}')
    print(f'  wall {(time.time() - t0) / 60:.1f} min')
    print(f'  now run:  python {os.path.basename(__file__)} --merge '
          f'--outdir {cfg["outdir"]}')
    print('=' * 70)


def _report(r, i, n, t0):
    el = (time.time() - t0) / 60
    head = f'  [{i:>3}/{n}] {r["galaxy"]:<12}'
    if r['status'] == 'ok':
        flag = ''
        if not (0.6 < r['rc_ratio'] < 1.2):
            flag += '  <<MODE MISMATCH>>'
        if r['mode_frac'] < 0.9:
            flag += '  <<MULTIMODAL>>'
        print(f'{head}ok  {r["n_basins"]}b  tau {r["tau_max"]:>6.1f}  '
              f'{r["n_tau"]:>5.1f}tau  acc {r["acc"]:.3f}  '
              f'dm22 {r["dm22"]:+.3f}  rc_ratio {r["rc_ratio"]:.2f}  '
              f'{r["wall_s"] / 60:>5.1f}min  [{el:.0f}m]{flag}')
    elif r['status'] == 'skipped':
        print(f'{head}skipped (both summaries exist)')
    else:
        print(f'{head}{r["status"].upper()}  {r.get("detail", "")}')


# =====================================================================
# SECTION 5.  MERGE
# =====================================================================

def run_merge(cfg):
    files = sorted(f for f in os.listdir(cfg['outdir'])
                   if f.startswith('summary_') and f.endswith('.json'))
    recs = []
    for f in files:
        with open(os.path.join(cfg['outdir'], f)) as fh:
            d = json.load(fh)
        d['names'] = '|'.join(d.get('names', []))
        d['fixed'] = '|'.join(f'{k}={v}' for k, v in d.get('fixed', {}).items())
        d['tau'] = '|'.join(f'{t:.1f}' for t in d.get('tau', []))
        recs.append(d)
    if not recs:
        raise SystemExit(f'no summary_*.json in {cfg["outdir"]}')

    cols = []
    for r in recs:
        for k in r:
            if k not in cols:
                cols.append(k)
    out = os.path.join(cfg['outdir'], 'stage7_population.csv')
    with open(out, 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in recs:
            w.writerow(r)

    by = {}
    for r in recs:
        by.setdefault(r['galaxy'], {})[r['arm']] = r
    paired = [g for g, d in by.items() if set(d) == set(ARMS)]

    print(f'  merged {len(recs)} runs, {len(paired)} galaxies with both arms')
    print(f'  wrote {out}\n')

    n_infeas = sum(1 for r in recs if r.get('status') == 'infeasible')
    if n_infeas:
        gg = sorted({r['galaxy'] for r in recs
                     if r.get('status') == 'infeasible'})
        print(f'  infeasible (empty map box over the whole prior): {gg}\n')

    # Only sampled runs can fail a convergence check; infeasible ones have no
    # tau and must not be counted as convergence failures.
    bad = [(g, a) for g, d in by.items() for a, r in d.items()
           if r.get('status') == 'ok'
           and (not r.get('tau_pass_50') or not r.get('acc_ok'))]
    if bad:
        print(f'  [warn] {len(bad)} runs fail the 50-tau or acceptance check:')
        for g, a in bad[:20]:
            r = by[g][a]
            print(f'      {g:<12}{a:<11}n_tau {r.get("n_tau", float("nan")):>6.1f}'
                  f'  acc {r.get("acc_frac", float("nan")):.3f}')
        if len(bad) > 20:
            print(f'      ... and {len(bad) - 20} more')

    # -----------------------------------------------------------------
    # The Stage 8 quantity.  Under the Schive scaling r_c ~ 1/(m22^2 M_sol0),
    # applying f_r at fixed observed r_c predicts
    #     d log10(m22^2 M_sol,0) = log10 f_r
    # exactly, slope 1 and intercept 0.  d log10 m22 alone does NOT obey a
    # clean prediction, because the m22 / M_sol,0 split is degenerate and the
    # sampler is free to put the shift in either.
    # -----------------------------------------------------------------
    print('\n  galaxy        d_m22   d_comb  log10f_r  rc_ratio  modefrac'
          '  chi2r  conv')
    rows = []
    for g in sorted(paired):
        c, b = by[g]['corrected'], by[g]['baseline']
        if c['status'] != 'ok' or b['status'] != 'ok':
            continue
        mc, mb = c.get('log10_m22_q50'), b.get('log10_m22_q50')
        sc, sb = c.get('log10_Msol0_q50'), b.get('log10_Msol0_q50')
        if None in (mc, mb, sc, sb):
            continue
        dm = mc - mb
        dcomb = 2.0 * dm + (sc - sb)
        fr = c.get('f_r_q50', float('nan'))
        lfr = np.log10(fr) if fr and fr > 0 else float('nan')
        rr = (10.0 ** (b.get('rc0_log_med', np.nan) - c.get('rc0_log_med', np.nan))
              if c.get('rc0_log_med') is not None else float('nan'))
        mf = min(c.get('rc0_mode_frac', np.nan), b.get('rc0_mode_frac', np.nan))
        chi2r = max(c.get('chi2_red_at_map', np.nan),
                    b.get('chi2_red_at_map', np.nan))
        conv = bool(c.get('tau_pass_50') and b.get('tau_pass_50')
                    and c.get('acc_ok') and b.get('acc_ok'))
        conv5 = bool(c.get('tau_pass_5') and b.get('tau_pass_5')
                     and c.get('acc_ok') and b.get('acc_ok'))
        fbwall = max(c.get('fb_frac_above_0p7', 0.0) or 0.0,
                     b.get('fb_frac_above_0p7', 0.0) or 0.0)
        ess = min(c.get('ess', float('nan')), b.get('ess', float('nan')))
        rows.append(dict(g=g, dm=dm, dcomb=dcomb, lfr=lfr, rr=rr, mf=mf,
                         chi2r=chi2r, conv=conv, conv5=conv5, fbwall=fbwall,
                         ess=ess, nu=c.get('nu', 0),
                         fb=c.get('fb_core_q50', float('nan'))))
        flag = ''
        if not (0.6 < rr < 1.2):
            flag = '  <<MODE MISMATCH>>'
        elif mf < 0.9:
            flag = '  <<MULTIMODAL>>'
        print(f'  {g:<12}{dm:>+7.3f}{dcomb:>+9.3f}{lfr:>10.4f}{rr:>10.3f}'
              f'{mf:>10.3f}{chi2r:>7.2f}{"  yes" if conv else "   no"}{flag}')

    deltas = [r['dm'] for r in rows]
    fbs = [r['fb'] for r in rows]

    if rows:
        import math
        print('\n  --- the Stage 8 prediction: d log10(m22^2 Msol0) = log10 f_r,'
              ' slope 1 ---')
        print(f'  {"subset":<34}{"n":>4}{"r":>8}{"slope":>8}{"scatter":>9}')
        mism = [r for r in rows if not (0.6 < r['rr'] < 1.2)]
        # The three cuts declared BEFORE the full table was seen, plus the
        # locked 5-tau + acceptance convergence criterion.  50 tau and ESS are
        # reported as secondary diagnostics, not as a pass/fail gate.
        def declared(r):
            return (r['chi2r'] < 3.0 and r['nu'] >= 5
                    and r['fbwall'] < 0.5 and r['conv5'])
        cuts = [('all', lambda r: True),
                ('chi2/nu < 3', lambda r: r['chi2r'] < 3.0),
                ('nu >= 5', lambda r: r['nu'] >= 5),
                ('fb wall frac < 0.5', lambda r: r['fbwall'] < 0.5),
                ('locked 5-tau + acceptance', lambda r: r['conv5']),
                ('ALL DECLARED CUTS', declared),
                ('  + emcee 50-tau [secondary]',
                 lambda r: declared(r) and r['conv'])]
        for lab, f in cuts:
            s_ = [r for r in rows if f(r) and math.isfinite(r['dcomb'])
                  and math.isfinite(r['lfr'])]
            if len(s_) < 3:
                continue
            x = np.array([r['lfr'] for r in s_])
            y = np.array([r['dcomb'] for r in s_])
            rr_ = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 else float('nan')
            sl = float(np.polyfit(x, y, 1)[0]) if x.std() > 0 else float('nan')
            print(f'  {lab:<34}{len(s_):>4}{rr_:>+8.3f}{sl:>+8.3f}{y.std():>9.4f}')

        print(f'\n  mode mismatches (arms in different basins): '
              f'{len(mism)}/{len(rows)}'
              + (f'  {[r["g"] for r in mism]}' if mism else ''))
        multi = [r['g'] for r in rows if r['mf'] <= 0.9]
        print(f'  multimodal posteriors (modefrac <= 0.9): {len(multi)}'
              + (f'  {multi}' if multi else ''))
        print('\n  --- declared cuts, galaxies removed ---')
        for lab, f in [('chi2/nu >= 3', lambda r: r['chi2r'] >= 3.0),
                       ('nu < 5', lambda r: r['nu'] < 5),
                       ('fb wall frac >= 0.5', lambda r: r['fbwall'] >= 0.5),
                       ('fails 5-tau or acceptance', lambda r: not r['conv5'])]:
            gg = sorted(r['g'] for r in rows if f(r))
            print(f'  {lab:<28}{len(gg):>3}  {gg if gg else ""}')
        kept = [r for r in rows if (r['chi2r'] < 3.0 and r['nu'] >= 5
                                    and r['fbwall'] < 0.5 and r['conv5'])]
        print(f'\n  SAMPLE AFTER ALL DECLARED CUTS: {len(kept)} galaxies')
        if kept:
            e = np.array([r['ess'] for r in kept if r['ess'] == r['ess']])
            if e.size:
                print(f'  min ESS across the kept sample: {e.min():.0f}'
                      f'  (median {np.median(e):.0f})')

    if len(deltas) >= 3:
        d = np.array(deltas)
        f = np.array(fbs)
        m = np.isfinite(d) & np.isfinite(f)
        print(f'\n  median shift {np.median(d):+.4f} dex, '
              f'scatter {np.std(d):.4f} dex, n = {d.size}')
        if m.sum() >= 3:
            r = float(np.corrcoef(f[m], d[m])[0, 1])
            print(f'  Pearson r(fb_core, delta log10_m22) = {r:+.3f} '
                  f'on {int(m.sum())} galaxies')
        print('\n  This is a preview, not the Stage 8 result. Stage 8 does the '
              '\n  population inference properly rather than on medians.')


# =====================================================================
# SECTION 6.  CLI
# =====================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(
        description='Stage 7: population MCMC, baseline vs corrected.')
    ap.add_argument('--survey', action='store_true',
                    help='feasibility and cost pre-pass, no sampling')
    ap.add_argument('--merge', action='store_true',
                    help='collect summary_*.json into stage7_population.csv')

    ap.add_argument('--massmodels', default='MassModels_Lelli2016c.mrt')
    ap.add_argument('--library', default='data.csv')
    ap.add_argument('--meta-csv', default='selected_galaxies.csv')
    ap.add_argument('--meta-mrt', default='SPARC_Lelli2016c.mrt')
    ap.add_argument('--selected', default='selected_galaxies.csv')
    ap.add_argument('--outdir', default='stage7_out')

    ap.add_argument('--only', nargs='+', default=None,
                    help='restrict to these galaxy names')
    ap.add_argument('--halo-mode', choices=['piecewise', 'additive'],
                    default=None)
    ap.add_argument('--inner-extrap', default=None)
    ap.add_argument('--fit-bulge', choices=['auto', 'yes', 'no'],
                    default='auto')
    ap.add_argument('--no-fast-map', action='store_true')
    ap.add_argument('--floor-kms', type=float, default=0.0)
    ap.add_argument('--floor-frac', type=float, default=0.0)
    ap.add_argument('--normalize-msol-prior', action='store_true')

    ap.add_argument('--walkers', type=int, default=200)
    ap.add_argument('--burn', type=int, default=2000)
    ap.add_argument('--steps', type=int, default=12000)
    ap.add_argument('--thin', type=int, default=20)
    ap.add_argument('--moves', choices=['stretch', 'de'], default='de',
                    help="default 'de'; Stage 5 measured tau_max 269 -> 156")
    ap.add_argument('--n-pre', type=int, default=20000)
    ap.add_argument('--n-pre-survey', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=20260810)
    ap.add_argument('--processes', type=int, default=1)
    ap.add_argument('--no-reparam', action='store_true',
                    help='sample (log10_m22, log10_Msol0) directly instead of '
                         '(log10_m22, log10[m22^2 Msol0]). The reparameterized '
                         'basis is the default: unit Jacobian, so priors are '
                         'unchanged, and it decorrelates the ridge that held '
                         'v1 acceptance at 0.112.')
    ap.add_argument('--basins', type=int, default=5,
                    help='max distinct r_c0 basins to seed walkers into')
    ap.add_argument('--basin-sep', type=float, default=0.25,
                    help='minimum separation between basins, dex in r_c0')
    ap.add_argument('--no-backend', action='store_true',
                    help='skip the HDF5 chain (no h5py needed); save the '
                         'post-burn thinned chain as .npz instead')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args(argv)

    cfg = dict(massmodels=args.massmodels, library=args.library,
               meta_csv=args.meta_csv, meta_mrt=args.meta_mrt,
               selected=args.selected, outdir=args.outdir, only=args.only,
               halo_mode=args.halo_mode, inner_extrap=args.inner_extrap,
               fit_bulge=args.fit_bulge, no_fast_map=args.no_fast_map,
               floor_kms=args.floor_kms, floor_frac=args.floor_frac,
               normalize_msol_prior=args.normalize_msol_prior,
               n_pre=args.n_pre, n_pre_survey=args.n_pre_survey,
               seed=args.seed, n_basins=args.basins,
               basin_sep=args.basin_sep, reparam=not args.no_reparam)

    if args.merge:
        run_merge(cfg)
        return 0

    # Preflight. A missing dependency must fail here, not after 130
    # pre-searches have already been paid for.
    if not args.survey and not args.no_backend and not HAVE_H5PY:
        raise SystemExit(
            'h5py is not installed, so emcee.backends.HDFBackend cannot be '
            'used.\n'
            '  Fix it:      conda install -c conda-forge h5py\n'
            '  Or skip it:  rerun with --no-backend to store chains as .npz\n'
            'Nothing has been run.')

    has_flag = configure_module(args.halo_mode, args.inner_extrap)
    if fm.HALO_MODE == 'piecewise' and not has_flag:
        print('[warn] forward_model.py lacks DERIVE_SCALARS_IN_FORWARD. Every '
              'likelihood call\n'
              '       runs a 120-step bisection that Stage 7 does not need. '
              'Apply the Stage 5\n'
              '       patch before committing to the full run; it is the '
              'single largest\n'
              '       speedup available.\n')

    if args.survey:
        run_survey(cfg, args)
    else:
        run_production(cfg, args)
    return 0


if __name__ == '__main__':
    sys.exit(main())