#!/usr/bin/env python3
"""
stage5_likelihood.py
====================
Paper 2, Stage 5.  Priors, nuisance rescaling, likelihood, posterior for one
SPARC galaxy.  No sampling here; stage5_run_smoke.py drives emcee.

Written against forward_model.py (Stage 4) as delivered.  Nothing in that file
is modified.  Two places where Stage 5 has to work around it are marked
WORKAROUND and explained in the accompanying notes.

Parameter vector, piecewise halo (fm.HALO_MODE == 'piecewise'):

    log10_m22   log10_Msol0   alpha   log10_rn   Yd   Yb   D   inc

Stage 4's DECISION C1 REVISED supersedes items 3 and 4 of the locked
procedure list, which still name V200 and c200 as sampled parameters.  They
are not sampled: continuity at r_a consumes one of them, and
derive_halo_scalars() returns (r200, M200, c200, V200) as OUTPUTS.  The
additive Stage 9 variant samples (log10_M200, c200) in place of log10_rn.
"""

from __future__ import annotations

import copy
import os
import numpy as np

import forward_model as fm


# =====================================================================
# SECTION 1.  PARAMETERS AND PRIORS
# =====================================================================

PIECEWISE_NAMES = ['log10_m22', 'log10_Msol0', 'alpha', 'log10_rn',
                   'Yd', 'Yb', 'D', 'inc']
ADDITIVE_NAMES = ['log10_m22', 'log10_Msol0', 'log10_M200', 'c200',
                  'Yd', 'Yb', 'D', 'inc']

# Flat priors.  log10_Msol0 is a PLACEHOLDER: the locked list never specified
# it and neither does Stage 4.  See the note on the m22 volume coupling.
UNIFORM = {
    'log10_m22':   (-3.0, 3.0),      # locked
    'log10_Msol0': (5.0, 11.0),      # PLACEHOLDER, must be settled
    'alpha':       (1.0, 7.0),       # locked, and Khelashvili Table 2
    'log10_rn':    (-1.0, 2.0),      # r_n in [0.1, 100] kpc, Stage 4 C1 note
    'log10_M200':  (8.0, 14.0),      # additive variant only
    'c200':        (0.0, 1000.0),    # additive variant only
}

LOGNORMAL = {
    'Yd': (np.log(0.5), 0.2303),     # 0.1 dex, Li et al. 2018
    'Yb': (np.log(0.7), 0.2303),
}

D_MIN = 0.05                          # Mpc
INC_MIN, INC_MAX = 10.0, 90.0         # deg

_LN2PI = float(np.log(2.0 * np.pi))

JITTER = {
    'log10_m22': 0.04, 'log10_Msol0': 0.04, 'alpha': 0.05,
    'log10_rn': 0.04, 'log10_M200': 0.03, 'c200': 0.3,
    'Yd': 0.01, 'Yb': 0.01, 'D': None, 'inc': 0.3,
}

BLOBS_DTYPE = [
    ('chi2', float), ('fb_core', float), ('eta', float),
    ('rc0_kpc', float), ('rc_kpc', float),
    ('f_r', float), ('f_rho', float), ('mass_closure', float),
    ('ln_W_msol', float), ('eta_outer_extrap', float),
]
_NBLOB = len(BLOBS_DTYPE)
_NANBLOB = tuple([np.nan] * _NBLOB)


# =====================================================================
# SECTION 2.  Xi = 0 COLLAPSE OF THE CORRECTION MAP
# =====================================================================
# Paper 2 fixes Xi = 0, so x1 = -1 and T_i(-1) = (-1)^i is a constant.  The
# 56-term degree-5 expansion collapses EXACTLY onto the 21 terms with
# j + k <= 5:
#
#     ln f = sum_ijk c_ijk T_i(-1) T_j(x2) T_k(x3)
#          = sum_jk [ sum_i (-1)^i c_ijk ] T_j(x2) T_k(x3)
#
# Algebra, not an approximation; __init__ asserts it against the Xi = 0
# library nodes to 1e-12 and refuses to run otherwise.  It exists because
# CorrectionMap.__call__ builds a 56-column design matrix out of ~168 numpy
# calls for what is, inside the MCMC, a single scalar evaluation.  Drop-in
# compatible with CorrectionMap, so forward_model takes it unchanged.

class Xi0Map:
    """(0, f_b_core, eta) -> (f_r, f_rho, in_box), exact on the Xi = 0 plane."""

    def __init__(self, cmap, verify=True):
        deg = cmap.degree
        self.degree = deg
        self.pairs = [(j, k) for j in range(deg + 1) for k in range(deg + 1 - j)]
        idx = {t: n for n, t in enumerate(cmap.trips)}
        self.c_fr = np.zeros(len(self.pairs))
        self.c_frho = np.zeros(len(self.pairs))
        for n, (j, k) in enumerate(self.pairs):
            for i in range(deg + 1 - j - k):
                m = idx[(i, j, k)]
                sgn = (-1.0) ** i
                self.c_fr[n] += sgn * cmap.c_fr[m]
                self.c_frho[n] += sgn * cmap.c_frho[m]
        self.full = cmap

        if verify:
            lib = cmap.library()
            m0 = lib[:, 0] == 0.0
            if m0.sum() == 0:
                raise RuntimeError('library has no Xi = 0 nodes to verify against')
            fb, eta = lib[m0, 1], lib[m0, 2]
            ref_r, ref_p, _ = cmap(np.zeros_like(fb), fb, eta)
            got_r, got_p, _ = self(0.0, fb, eta)
            e = max(float(np.abs(got_r / ref_r - 1).max()),
                    float(np.abs(got_p / ref_p - 1).max()))
            if e > 1e-12:
                raise RuntimeError(f'Xi0Map collapse disagrees with CorrectionMap '
                                   f'by {e:.3e}; refusing to use it')
            self.verify_error = e
            self.n_verify = int(m0.sum())
        else:
            self.verify_error = np.nan
            self.n_verify = 0

    @staticmethod
    def _x23(fb, eta):
        x2 = 2.0 * fb / fm.BOX_FB[1] - 1.0
        x3 = (2.0 * (np.log(eta) - np.log(fm.BOX_ETA[0]))
              / (np.log(fm.BOX_ETA[1]) - np.log(fm.BOX_ETA[0])) - 1.0)
        return x2, x3

    def _scalar(self, fb, eta):
        """Pure-Python scalar path; this is the one the MCMC hits."""
        d = self.degree
        x2, x3 = self._x23(fb, eta)
        T2 = [1.0, x2]
        T3 = [1.0, x3]
        for _ in range(2, d + 1):
            T2.append(2.0 * x2 * T2[-1] - T2[-2])
            T3.append(2.0 * x3 * T3[-1] - T3[-2])
        sr = sp = 0.0
        for n, (j, k) in enumerate(self.pairs):
            b = T2[j] * T3[k]
            sr += self.c_fr[n] * b
            sp += self.c_frho[n] * b
        return float(np.exp(sr)), float(np.exp(sp))

    def __call__(self, Xi, fb, eta):
        if np.ndim(Xi) == 0 and np.ndim(fb) == 0 and np.ndim(eta) == 0:
            if abs(float(Xi)) > 1e-12:
                raise ValueError('Xi0Map is only valid at Xi = 0')
            ok = (np.isfinite(fb) and np.isfinite(eta)
                  and fm.BOX_FB[0] <= fb <= fm.BOX_FB[1]
                  and fm.BOX_ETA[0] <= eta <= fm.BOX_ETA[1])
            fbc = min(max(fb if np.isfinite(fb) else 0.0,
                          fm.BOX_FB[0]), fm.BOX_FB[1])
            etac = min(max(eta if np.isfinite(eta) else 1.0,
                           fm.BOX_ETA[0]), fm.BOX_ETA[1])
            f_r, f_rho = self._scalar(fbc, etac)
            return f_r, f_rho, bool(ok)

        Xi = np.atleast_1d(np.asarray(Xi, float))
        fb = np.atleast_1d(np.asarray(fb, float))
        eta = np.atleast_1d(np.asarray(eta, float))
        Xi, fb, eta = np.broadcast_arrays(Xi, fb, eta)
        if np.any(np.abs(Xi) > 1e-12):
            raise ValueError('Xi0Map is only valid at Xi = 0')
        in_box = (np.isfinite(fb) & np.isfinite(eta)
                  & (fb >= fm.BOX_FB[0]) & (fb <= fm.BOX_FB[1])
                  & (eta >= fm.BOX_ETA[0]) & (eta <= fm.BOX_ETA[1]))
        fbc = np.clip(np.nan_to_num(fb, nan=0.0), *fm.BOX_FB)
        etac = np.clip(np.nan_to_num(eta, nan=1.0), *fm.BOX_ETA)
        x2, x3 = self._x23(fbc, etac)
        T2 = [np.ones_like(x2), x2]
        T3 = [np.ones_like(x3), x3]
        for _ in range(2, self.degree + 1):
            T2.append(2.0 * x2 * T2[-1] - T2[-2])
            T3.append(2.0 * x3 * T3[-1] - T3[-2])
        A = np.column_stack([T2[j] * T3[k] for j, k in self.pairs])
        f_r, f_rho = np.exp(A @ self.c_fr), np.exp(A @ self.c_frho)
        if f_r.size == 1:
            return float(f_r[0]), float(f_rho[0]), bool(in_box[0])
        return f_r, f_rho, in_box


# =====================================================================
# SECTION 3.  DISTANCE RESCALING OF A STAGE 4 GALAXY
# =====================================================================
# WORKAROUND 1.  forward_model(gal, theta, cmap, R=...) accepts custom radii,
# but Galaxy._g_at and Galaxy.M_disk_enclosed interpolate against gal.R and
# gal._Mdisk_cum, which sit at the CATALOG distance.  Handing rescaled radii
# to an un-rescaled galaxy would read the baryon curves at the wrong places.
# So the galaxy is rescaled instead.
#
# Under D -> D' with s = D'/D, at fixed observed angular size and flux:
#     R      -> R s              (angular size fixed)
#     V_k    -> V_k sqrt(s)      (M ~ D^2, R ~ D, so V^2 = GM/R ~ D)
#     g_k    -> g_k s            (g = |V| V)
#     Sigma  -> Sigma            (L/pc^2 is distance independent)
#     M_disk -> M_disk s^2       (2 pi int Sigma R dR, Sigma fixed, R ~ s)
#     Rd     -> Rd s
#     slopes -> unchanged        (d ln g / d ln R is scale free)
# Note this makes R_min distance dependent, so REQUIRE_MEASURED_ETA couples
# the soliton size to the sampled distance.  That is correct, not incidental.
#
# Rebuilding Galaxy() per call would redo three polyfits and a cumulative
# integral.  A shallow copy with rebound arrays is O(N) and numerically
# identical.

def rescale_galaxy(gal, D_trial):
    s = float(D_trial) / float(gal.D)
    if abs(s - 1.0) < 1e-14:
        return gal, 1.0
    g = copy.copy(gal)
    g.D = float(D_trial)
    g.R = gal.R * s
    g.g_gas = gal.g_gas * s
    g.g_disk = gal.g_disk * s
    g.g_bul = gal.g_bul * s
    g._Mdisk_cum = gal._Mdisk_cum * s * s
    g.Rmin = float(gal.Rmin * s)
    g.Rmax = float(gal.Rmax * s)
    g.Rd = float(gal.Rd * s) if np.isfinite(gal.Rd) else np.nan
    # SBdisk, s_gas, s_disk, s_bul, Vobs, e_Vobs deliberately untouched.
    return g, s


# =====================================================================
# SECTION 4.  CONTEXT
# =====================================================================

class Context:
    """Everything a likelihood call needs that does not change with theta."""

    def __init__(self, gal, cmap, D0, eD0, inc0, einc0,
                 halo_mode=None, fit_bulge=None,
                 apply_correction=True, floor_kms=0.0, floor_frac=0.0,
                 normalize_msol_prior=False):
        self.gal = gal
        self.cmap = cmap
        self.D0 = float(D0)
        self.eD0 = float(eD0)
        self.inc0 = float(inc0)
        self.einc0 = float(einc0)
        self.halo_mode = fm.HALO_MODE if halo_mode is None else halo_mode
        self.apply_correction = bool(apply_correction)
        self.floor_kms = float(floor_kms)
        self.floor_frac = float(floor_frac)
        self.normalize_msol_prior = bool(normalize_msol_prior)

        if abs(gal.D - self.D0) > 1e-6 * max(1.0, self.D0):
            raise ValueError(f'{gal.name}: MassModels D = {gal.D} but catalogue '
                             f'D0 = {self.D0}. Reconcile before fitting.')
        if self.eD0 <= 0 or self.einc0 <= 0:
            raise ValueError(f'{gal.name}: catalogue errors must be positive '
                             f'(e_D={self.eD0}, e_Inc={self.einc0})')

        names = (PIECEWISE_NAMES if self.halo_mode == 'piecewise'
                 else ADDITIVE_NAMES)
        self.fixed = {}
        if fit_bulge is None:
            fit_bulge = bool(np.any(np.abs(gal.g_bul) > 0))
        self.fit_bulge = bool(fit_bulge)
        if not self.fit_bulge:
            names = [n for n in names if n != 'Yb']
            self.fixed['Yb'] = 0.7
        self.names = names
        self.ndim = len(names)
        self.sin_i0 = float(np.sin(np.deg2rad(self.inc0)))
        self.n_points = int(gal.R.size)

    # ---- theta handling ---------------------------------------------
    def unpack(self, theta):
        p = dict(self.fixed)
        for n, v in zip(self.names, np.asarray(theta, float)):
            p[n] = float(v)
        return p

    def to_stage4_theta(self, p):
        th = dict(m22=10.0 ** p['log10_m22'],
                  log10_Msol0=p['log10_Msol0'],
                  Yd=p['Yd'], Yb=p['Yb'])
        if self.halo_mode == 'piecewise':
            th['alpha'] = p['alpha']
            th['log10_rn'] = p['log10_rn']
        else:
            # WORKAROUND 2.  forward_model reads theta['log10_rn'] BEFORE the
            # HALO_MODE branch, so the additive path raises KeyError without a
            # dummy.  It is unused there.  alpha likewise only reaches diag.
            th['alpha'] = fm.ALPHA_FIDUCIAL
            th['log10_rn'] = 1.0
            th['log10_M200'] = p['log10_M200']
            th['c200'] = p['c200']
        return th

    # ---- the m22-dependent M_sol,0 volume ---------------------------
    def msol_cap(self, m22, Rmin_trial):
        """Largest log10 M_sol,0 with r_c0 >= R_min, i.e. exactly the boundary
        REQUIRE_MEASURED_ETA enforces, since r_c0 = K / (m22^2 M_sol,0)."""
        return float(np.log10(fm.K_M_RC / (m22 ** 2 * Rmin_trial)))

    def ln_W_msol(self, m22, Rmin_trial):
        lo, hi = UNIFORM['log10_Msol0']
        w = min(hi, self.msol_cap(m22, Rmin_trial)) - lo
        return float(np.log(w)) if w > 0 else -np.inf


# =====================================================================
# SECTION 5.  PRIORS
# =====================================================================

def log_prior(theta, ctx):
    p = ctx.unpack(theta)
    lp = 0.0
    for n in ctx.names:
        if n == 'log10_Msol0':
            a, b = UNIFORM['log10_Msol0']
            if not (a <= p[n] <= b):
                return -np.inf, p
            if not ctx.normalize_msol_prior:
                lp -= np.log(b - a)
        elif n in UNIFORM:
            a, b = UNIFORM[n]
            if not (a <= p[n] <= b):
                return -np.inf, p
            lp -= np.log(b - a)
        elif n in LOGNORMAL:
            mu, sg = LOGNORMAL[n]
            if p[n] <= 0.0:
                return -np.inf, p
            lp += (-np.log(p[n]) - np.log(sg) - 0.5 * _LN2PI
                   - 0.5 * ((np.log(p[n]) - mu) / sg) ** 2)
        elif n == 'D':
            if p['D'] <= D_MIN:
                return -np.inf, p
            lp += (-np.log(ctx.eD0) - 0.5 * _LN2PI
                   - 0.5 * ((p['D'] - ctx.D0) / ctx.eD0) ** 2)
        elif n == 'inc':
            if not (INC_MIN <= p['inc'] <= INC_MAX):
                return -np.inf, p
            lp += (-np.log(ctx.einc0) - 0.5 * _LN2PI
                   - 0.5 * ((p['inc'] - ctx.inc0) / ctx.einc0) ** 2)
        else:
            raise ValueError(f'no prior defined for {n}')

    if 'c200' in ctx.names and p['c200'] <= 0.0:
        return -np.inf, p

    if ctx.normalize_msol_prior:
        # Conditional prior: log10 M_sol,0 uniform over the interval that
        # REQUIRE_MEASURED_ETA actually leaves open at this m22 and this
        # distance.  Removes the m22-dependent prior volume from the marginal.
        s = p['D'] / ctx.D0
        m22 = 10.0 ** p['log10_m22']
        cap = ctx.msol_cap(m22, ctx.gal.Rmin * s)
        lo, hi = UNIFORM['log10_Msol0']
        if p['log10_Msol0'] > cap:
            return -np.inf, p
        w = min(hi, cap) - lo
        if w <= 0:
            return -np.inf, p
        lp -= np.log(w)

    return (lp if np.isfinite(lp) else -np.inf), p


def sample_prior(rng, ctx):
    """Exact prior draw, for the prior-only diagnostic run."""
    out = []
    for n in ctx.names:
        if n in UNIFORM:
            out.append(rng.uniform(*UNIFORM[n]))
        elif n in LOGNORMAL:
            out.append(float(np.exp(rng.normal(*LOGNORMAL[n]))))
        elif n == 'D':
            out.append(max(D_MIN * 1.01, rng.normal(ctx.D0, ctx.eD0)))
        elif n == 'inc':
            out.append(float(np.clip(rng.normal(ctx.inc0, ctx.einc0),
                                     INC_MIN + 1e-6, INC_MAX - 1e-6)))
    return np.array(out, float)


def sample_init_proposal(rng, ctx):
    """Seeding proposal only; never enters the posterior.

    Draws r_c0 log-uniformly in [R_min, R_max/2] and INVERTS
    M_sol,0 = K / (m22^2 r_c0).  A flat draw in log10 M_sol,0 puts almost every
    walker outside the box, because M_sol,0 * r_c0 is pinned by m22 and the box
    constrains r_c0, not M_sol,0.
    """
    g = ctx.gal
    m22 = 10.0 ** rng.uniform(-1.5, 0.5)
    rc0 = float(np.exp(rng.uniform(np.log(1.02 * g.Rmin),
                                   np.log(max(1.05 * g.Rmin, 0.5 * g.Rmax)))))
    lM = float(np.log10(fm.K_M_RC / (m22 ** 2 * rc0)))
    out = []
    for n in ctx.names:
        if n == 'log10_m22':
            out.append(float(np.log10(m22)))
        elif n == 'log10_Msol0':
            out.append(lM)
        elif n == 'alpha':
            out.append(rng.uniform(1.0, 7.0))
        elif n == 'log10_rn':
            out.append(rng.uniform(0.0, 1.7))
        elif n == 'log10_M200':
            out.append(rng.uniform(10.0, 13.0))
        elif n == 'c200':
            out.append(rng.uniform(3.0, 30.0))
        elif n in LOGNORMAL:
            out.append(float(np.exp(rng.normal(*LOGNORMAL[n]))))
        elif n == 'D':
            out.append(max(D_MIN * 1.01, rng.normal(ctx.D0, ctx.eD0)))
        elif n == 'inc':
            out.append(float(np.clip(rng.normal(ctx.inc0, ctx.einc0),
                                     INC_MIN + 1e-6, INC_MAX - 1e-6)))
    return np.array(out, float)


# =====================================================================
# SECTION 6.  LIKELIHOOD
# =====================================================================
# Procedure 6 nuisance scalings, with the normalisation written in the
# INVARIANT line-of-sight frame.  The measured quantities are the angular
# radius and V_los = V_obs sin i0, whose error sigma_los = e_Vobs sin i0 does
# not depend on any parameter.  Rescaled to the deprojected frame,
# sigma' = sigma_los / sin i', so
#
#     ln norm = -0.5 sum ln(2 pi sigma'^2 sin^2 i')
#
# which with SPARC errors alone is a constant, as it must be.  Writing the
# naive -0.5 sum ln(2 pi sigma'^2) instead adds a spurious + N ln sin i' and
# pulls the inclination toward 90 degrees.  With the procedure-10 absolute
# floor the term stops being constant and this form stays correct.

def log_likelihood(theta, ctx, return_model=False):
    p = ctx.unpack(theta)

    sin_i = float(np.sin(np.deg2rad(p['inc'])))
    if not np.isfinite(sin_i) or sin_i <= 0.0:
        out = (-np.inf,) + _NANBLOB
        return out if not return_model else (out, None)

    gal_s, s = rescale_galaxy(ctx.gal, p['D'])
    k = ctx.sin_i0 / sin_i
    Vobs = ctx.gal.Vobs * k
    eVobs = ctx.gal.e_Vobs * k

    m22 = 10.0 ** p['log10_m22']
    lnW = ctx.ln_W_msol(m22, gal_s.Rmin)

    try:
        res = fm.forward_model(gal_s, ctx.to_stage4_theta(p), ctx.cmap,
                               apply_correction=ctx.apply_correction)
    except Exception:
        out = (-np.inf,) + _NANBLOB
        return out if not return_model else (out, None)

    d = res['diag']
    blob = (float(d['fb_core']), float(d['eta']),
            float(d['rc0_kpc']), float(d['rc_kpc']),
            float(d['f_r']), float(d['f_rho']), float(d['mass_closure']),
            lnW, float(d['eta_outer_extrapolated']))

    if not res['valid']:
        out = (-np.inf, np.nan) + blob
        return out if not return_model else (out, None)

    V = np.asarray(res['V_model'], float)
    if V.shape != Vobs.shape or not np.all(np.isfinite(V)):
        out = (-np.inf, np.nan) + blob
        return out if not return_model else (out, None)

    sig2 = eVobs ** 2 + ctx.floor_kms ** 2 + (ctx.floor_frac * Vobs) ** 2
    chi2 = float(np.sum((Vobs - V) ** 2 / sig2))
    sig2_los = sig2 * sin_i ** 2
    lnL = -0.5 * chi2 - 0.5 * float(np.sum(np.log(2.0 * np.pi * sig2_los)))

    out = (lnL, chi2) + blob
    if not return_model:
        return out
    return out, dict(R=gal_s.R, Vobs=Vobs, eVobs=eVobs, sig=np.sqrt(sig2),
                     V_model=V, V_bar=np.asarray(res['V_bar'], float),
                     V_sol=np.asarray(res['V_sol'], float),
                     V_halo=np.asarray(res['V_halo'], float),
                     gal_s=gal_s, theta4=ctx.to_stage4_theta(p), diag=d)


def make_log_posterior(ctx, prior_only=False):
    """emcee callable returning (logp, chi2, ...) in BLOBS_DTYPE order."""
    def log_posterior(theta):
        lp, _ = log_prior(theta, ctx)
        if not np.isfinite(lp):
            return (-np.inf,) + _NANBLOB
        if prior_only:
            return (lp,) + _NANBLOB
        out = log_likelihood(theta, ctx)
        lnL, rest = out[0], out[1:]
        if not np.isfinite(lnL):
            return (-np.inf,) + rest
        return (lp + lnL,) + rest
    return log_posterior


# =====================================================================
# SECTION 7.  CATALOGUE METADATA (D, e_D, Inc, e_Inc)
# =====================================================================
# MassModels_Lelli2016c.mrt carries D but not inclination, so Stage 5 needs a
# second source.  selected_galaxies.csv (Stage 2) is tried first, then
# SPARC_Lelli2016c.mrt.

_ALIASES = {
    'name': ['Galaxy', 'galaxy', 'name', 'Name', 'ID', 'id'],
    'D':    ['D', 'Dist', 'Distance', 'D_Mpc', 'dist'],
    'eD':   ['e_D', 'eD', 'e_Dist', 'errD', 'D_err', 'e_dist'],
    'inc':  ['Inc', 'inc', 'Inclination', 'i', 'incl'],
    'einc': ['e_Inc', 'einc', 'e_inc', 'err_Inc', 'i_err', 'e_incl'],
}


def meta_from_csv(path, name):
    import csv
    with open(path, newline='') as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f'{path} is empty')
    hdr = list(rows[0].keys())

    def pick(key):
        for c in _ALIASES[key]:
            if c in hdr:
                return c
        raise KeyError(f'{path}: no column for {key!r}; tried {_ALIASES[key]}; '
                       f'header is {hdr}')
    cn, cD, ce, ci, cei = (pick(k) for k in ('name', 'D', 'eD', 'inc', 'einc'))
    for r in rows:
        if str(r[cn]).strip() == name:
            return dict(D0=float(r[cD]), eD0=float(r[ce]),
                        inc0=float(r[ci]), einc0=float(r[cei]), src=path)
    raise KeyError(f'{name} not found in {path}')


def meta_from_mrt(path, name):
    """SPARC_Lelli2016c.mrt column order:
    Galaxy T D e_D f_D Inc e_Inc L e_L Reff SBeff Rdisk SBdisk MHI RHI
    Vflat e_Vflat Q Ref."""
    with open(path) as fh:
        lines = fh.read().splitlines()
    start = 0
    for i, ln in enumerate(lines):
        if ln.startswith('---'):
            start = i + 1
    for ln in lines[start:]:
        t = ln.split()
        if len(t) < 18:
            continue
        try:
            float(t[0])
            continue                     # first field must be a name
        except ValueError:
            pass
        if t[0] != name:
            continue
        return dict(D0=float(t[2]), eD0=float(t[3]),
                    inc0=float(t[5]), einc0=float(t[6]),
                    Q=int(float(t[17])), src=path)
    raise KeyError(f'{name} not found in {path}')


def load_meta(name, csv_path=None, mrt_path=None):
    tried = []
    for fn, pth in ((meta_from_csv, csv_path), (meta_from_mrt, mrt_path)):
        if pth and os.path.exists(pth):
            try:
                return fn(pth, name)
            except (KeyError, ValueError, IndexError) as e:
                tried.append(f'{pth}: {e}')
    raise RuntimeError(f'could not read D, e_D, Inc, e_Inc for {name}. '
                       + ('Tried: ' + ' | '.join(tried) if tried
                          else 'No catalogue file was given.'))
