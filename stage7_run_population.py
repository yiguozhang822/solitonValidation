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


def make_ball(best_th, ctx, logpost, nwalkers, seed):
    """Stage 5's initial_ball, with the pre-search already done."""
    rng = np.random.default_rng(seed)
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
            raise RuntimeError(f'{ctx.gal.name}: could not seed walker {i} '
                               f'with a finite posterior')
    return p0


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


def run_one(payload):
    """Worker entry point.  Plain data in, plain data out, so it pickles."""
    name, arm, cfg, run = payload
    t_start = time.time()
    try:
        configure_module(cfg['halo_mode'], cfg['inner_extrap'])
        js, h5, npz, tag = job_paths(cfg, name, arm)

        if os.path.exists(js) and not run['force']:
            return dict(galaxy=name, arm=arm, status='skipped', tag=tag)

        gal, meta, ctx_both = load_galaxy(name, cfg)
        ctx = ctx_both[arm]
        logpost = L.make_log_posterior(ctx)

        seed = galaxy_seed(name, cfg['seed'])
        cands = draw_candidates(ctx_both['corrected'], seed, cfg['n_pre'])
        best_th, best_lp, frac = score_candidates(cands, logpost)
        if best_th is None:
            rec = dict(galaxy=name, arm=arm, status='infeasible', tag=tag,
                       halo_mode=fm.HALO_MODE, ndim=int(ctx.ndim),
                       n_points=int(ctx.n_points), seed=int(seed),
                       n_pre=int(cfg['n_pre']), finite_frac=0.0,
                       detail=f'no finite posterior in {cfg["n_pre"]} draws')
            # Written to disk so a rerun skips the 20000-draw pre-search rather
            # than paying for it again, and so --merge can report the count.
            with open(js, 'w') as fh:
                json.dump(rec, fh, indent=1, sort_keys=True)
            return dict(galaxy=name, arm=arm, status='infeasible', tag=tag,
                        detail=rec['detail'])

        nwalkers = max(run['walkers'], 2 * ctx.ndim + 2)
        # Jitter stream offset by arm so the two arms do not share walker
        # perturbations, but each is reproducible on its own.
        ball_seed = seed + (0 if arm == 'corrected' else 7919)
        p0 = make_ball(best_th, ctx, logpost, nwalkers, ball_seed)

        if run['no_backend']:
            backend = None
            chain_file = os.path.basename(npz)
        else:
            if not HAVE_H5PY:
                raise ImportError(
                    'h5py is not installed, so emcee cannot write an HDF5 '
                    'chain. Either `conda install -c conda-forge h5py` or '
                    'pass --no-backend to store chains as .npz instead.')
            if os.path.exists(h5) and run['force']:
                os.remove(h5)
            backend = emcee.backends.HDFBackend(h5)
            backend.reset(nwalkers, ctx.ndim)
            chain_file = os.path.basename(h5)

        moves = ([(emcee.moves.StretchMove(a=2.0), 1.0)]
                 if run['moves'] == 'stretch' else
                 [(emcee.moves.DEMove(), 0.8),
                  (emcee.moves.DESnookerMove(), 0.2)])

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
        wall = time.time() - t_start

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
            moves=run['moves'], seed=int(seed), ball_seed=int(ball_seed),
            n_pre=int(cfg['n_pre']), finite_frac=float(frac),
            best_presearch_logp=float(best_lp),
            acc_frac=acc, acc_ok=bool(0.1 <= acc <= 0.7),
            tau=[float(t) for t in tau], tau_max=tau_max, n_tau=float(n_tau),
            tau_pass_5=bool(np.isfinite(n_tau) and n_tau >= 5),
            tau_pass_50=bool(np.isfinite(n_tau) and n_tau >= 50),
            n_post=int(flat.shape[0]), discard_extra=int(extra),
            wall_s=float(wall), chain=chain_file)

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

        # Domain-wall occupancy: what fraction of the posterior sits against
        # the f_b = 0.8 map edge.  A high number means the galaxy is being
        # held by the wall rather than by the data, and Stage 8 needs to know.
        fbp = blobs['fb_core'][np.isfinite(blobs['fb_core'])]
        out['fb_frac_above_0p7'] = (float((fbp > 0.7).mean())
                                    if fbp.size else float('nan'))

        if run['no_backend']:
            # Only the post-burn, thinned, flattened chain survives. That is
            # enough for Stage 8 and for the corner plots, but NOT enough to
            # re-estimate tau or to extend the run, so tau/acceptance are
            # recorded in the JSON above and cannot be recomputed later.
            np.savez_compressed(
                npz, flat=flat, logp=logp, names=np.array(ctx.names),
                **{f'blob_{k}': v for k, v in blobs.items()})

        with open(js, 'w') as fh:
            json.dump(out, fh, indent=1, sort_keys=True)
        return dict(galaxy=name, arm=arm, status='ok', tag=tag,
                    wall_s=out['wall_s'], acc=acc, tau_max=tau_max,
                    n_tau=out['n_tau'],
                    m22=out.get('log10_m22_q50', float('nan')))

    except Exception as exc:
        return dict(galaxy=name, arm=arm, status='error',
                    detail=f'{type(exc).__name__}: {exc}',
                    trace=traceback.format_exc()[-2000:],
                    wall_s=time.time() - t_start)


def run_production(cfg, args):
    names = galaxy_names(cfg)
    run = dict(walkers=args.walkers, burn=args.burn, steps=args.steps,
               thin=args.thin, moves=args.moves, force=args.force,
               no_backend=args.no_backend)
    jobs = [(n, a, cfg, run) for n in names for a in ARMS]
    os.makedirs(cfg['outdir'], exist_ok=True)

    print(f'Stage 7 production: {len(names)} galaxies x {len(ARMS)} arms '
          f'= {len(jobs)} runs')
    print(f'  {args.walkers} walkers, {args.burn} burn, {args.steps} '
          f'production, thin {args.thin}, moves={args.moves}')
    print(f'  {args.processes} process(es), outdir {cfg["outdir"]}\n')

    t0 = time.time()
    done = {'ok': 0, 'skipped': 0, 'infeasible': 0, 'error': 0}
    results = []

    if args.processes <= 1:
        it = (run_one(j) for j in jobs)
        for r in it:
            results.append(r)
            done[r['status']] += 1
            _report(r, len(results), len(jobs), t0)
    else:
        with ProcessPoolExecutor(max_workers=args.processes) as ex:
            futs = {ex.submit(run_one, j): (j[0], j[1]) for j in jobs}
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
    head = f'  [{i:>3}/{n}] {r["galaxy"]:<12}{r["arm"]:<11}'
    if r['status'] == 'ok':
        print(f'{head}ok    tau_max {r["tau_max"]:>7.1f}  '
              f'{r["n_tau"]:>5.1f} tau  acc {r["acc"]:.3f}  '
              f'{r["wall_s"] / 60:>5.1f} min   [{el:.0f} min elapsed]')
    elif r['status'] == 'skipped':
        print(f'{head}skipped (summary exists)')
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

    print('\n  log10_m22 posterior median, corrected minus baseline')
    print(f'  {"galaxy":<12}{"corr":>9}{"base":>9}{"delta":>9}'
          f'{"fb_q50":>9}')
    deltas, fbs = [], []
    for g in sorted(paired):
        c, b = by[g]['corrected'], by[g]['baseline']
        if c['status'] != 'ok' or b['status'] != 'ok':
            continue
        mc, mb = c.get('log10_m22_q50'), b.get('log10_m22_q50')
        if mc is None or mb is None:
            continue
        fb = c.get('fb_core_q50', float('nan'))
        deltas.append(mc - mb)
        fbs.append(fb)
        print(f'  {g:<12}{mc:>9.3f}{mb:>9.3f}{mc - mb:>9.3f}{fb:>9.3f}')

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
               seed=args.seed)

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