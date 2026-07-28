#!/usr/bin/env python3
"""
forward_model.py
================
Paper 2, Stage 4.  Galaxy name + parameter vector in, V_model(R) out.

    V_model^2(R) = V_bar^2(R) + V_sol^2(R) + V_halo^2(R)

Scope, deliberately: no likelihood, no priors, no emcee, no fitting.
Everything here is deterministic given (galaxy, theta).

Paper 2 roadmap.  Always "stages", never "steps".  This numbering is fixed;
do not deviate from it and do not invent alternatives.

    Stage 1   Data collection (SPARC).  DONE
    Stage 2   Data checking / sample verification, 66 spirals, four cuts.  DONE
    Stage 3   Profile fidelity check.  DONE
    Stage 4   Forward model.  THIS FILE
    Stage 5   Likelihood + single-galaxy MCMC smoke test
    Stage 6   Map-accuracy and resolution gate: deepest-compression points,
              eigenvalue / grid-resolution discrepancy
    Stage 7   Full population MCMC across the 66 spirals, baseline vs corrected
    Stage 8   Population-level consistency test, headline result
    Stage 9   Robustness sweep: selection cuts, priors, halo models,
              soliton-halo relation
    Stage 10  Write-up

Usage
-----
    python forward_model.py --selftest
    python forward_model.py --demo
    python forward_model.py --calibrate          # runs ONE BVP solve, opt-in only

Paths (override with flags):
    --massmodels  MassModels_Lelli2016c.mrt
    --library     data.csv  (or step6_continuation_library.csv, identical)
    --outdir      .

Design decisions made in this file, each flagged DECISION and each reversible
through a module constant so Stage 9 can vary it.
"""

import argparse
import hashlib
import os
import sys

import numpy as np

# =====================================================================
# SECTION 0.  MODULE CONSTANTS AND THE DECISIONS THEY ENCODE
# =====================================================================

# ---- CODATA 2018 / IAU 2015 nominal ---------------------------------
HBAR = 1.054571817e-34            # J s
EV_J = 1.602176634e-19            # J          (exact)
C_MS = 2.99792458e8               # m / s      (exact)
G_SI = 6.67430e-11                # m^3 kg^-1 s^-2
GM_SUN = 1.32712440018e20         # m^3 s^-2   (IAU nominal, GM_sun)
KPC_M = 3.0856775814913673e19     # m

# G in the units the rest of this file uses:  kpc (km/s)^2 / Msun
G_KPC = GM_SUN / KPC_M / 1.0e6    # = 4.3009173e-6

# ---- Paper 1 solver invariant ---------------------------------------
# Half-density core radius of the isolated soliton in the BVP solver's
# dimensionless grid units.  This is the ONLY number imported from the
# Paper 1 numerics; everything physical is derived from it below.
# Source: IsolatedSolitonBaseline.py / SolitonModified.py, find_core_radius().
X_C0 = 1.299271

# ---- Recorded BVP calibration ---------------------------------------
# Fill these in from ONE `--calibrate` run.  The self-test then asserts the
# analytic unit bridge against them with no BVP solve in the test path.
# This is the ONLY unit-bridge check independent of test A1: every literature
# anchor (Schive 1.9e7, Davies & Mocz 2.2e8, the 5.5e12 core mass-radius form)
# descends from the same Schive fitting formula and agrees with A1's anchor to
# under 4%, so no re-anchoring produces an independent test.  The BVP does.
CALIB_MU0 = 2.062237455   # mu0 measured, BVP mass integral
CALIB_XC0 = 1.299271438   # x_c0 measured, half-density radius
CALIB_DATE = '2026-07-27'
CALIB_LIB_SHA = ''        # sha256 prefix of data.csv at calibration time
# Measured seam: mu0_BVP / mu0_Schive-implied = 2.062237 / 2.022279 = +1.98%.
# The Schive fitting formula understates the true soliton's TOTAL mass by ~2%
# at fixed (r_c, rho_c).  Both Paper 2 arms use the Schive shape, so this is
# common-mode and cancels in the corrected-vs-uncorrected difference; it
# survives only as a ~1% offset on any ABSOLUTE V_sol, which is Stage 6's
# problem, not Stage 8's.  State it, do not tune it away.

# ---- Schive et al. 2014a profile ------------------------------------
SCHIVE_A = 0.091                  # rho = rho_c [1 + A (r/r_c)^2]^-8
SCHIVE_P = 8

# ---- DECISION A1: normalization of rho_c ----------------------------
# Two self-consistent choices; see the header note in the reply.
#   'bvp'       rho_c = [hbar^2 / (4 pi G m^2)] * X_C0^4 / r_c^4
#               exact for the true SP soliton given its half-density radius,
#               uses only X_C0 from Paper 1.  Evaluates to 1.9379e7.
#   'literature' rho_c = 1.9e7 m22^-2 (r_c/kpc)^-4  (Schive 2014a, rounded)
# The two differ by 2.0%, which is the same order as the Gap E mass seam.
RHO_NORM_MODE = 'bvp'
RHO_NORM_LITERATURE = 1.9e7       # Msun kpc^-3, m22 = 1, r_c = 1 kpc

# ---- DECISION D1: how eta is read off a real galaxy -----------------
# Plummer enclosed-mass ratio matched at r_c0 and PLUMMER_MATCH_FACTOR * r_c0,
# inverted in closed form.  Closed form matters: an optimizer inside the
# likelihood would dominate the MCMC cost and add nondeterminism.
PLUMMER_MATCH_FACTOR = 2.0

# ---- DECISION D2: inward extrapolation of V_bar ---------------------
# SPARC tabulates V_gas/V_disk/V_bul only at observed radii.  r_c0 is often
# inside R_min, so eta has to be read off an extrapolation.
#
# 'solid_body' imposes V^2 ~ R^2 on every component.  It is regular at the
# origin but it is also a trap: if BOTH matching radii fall inside R_min then
# M ~ R^3 for all components, the mass ratio is exactly k^-3, and eta is
# rejected at the eta -> inf edge no matter what the baryons do.  NGC2841
# returns mass_ratio = 0.125 to the digit under this rule.
#
# 'powerlaw' instead fits d ln|g| / d ln R to the innermost N_INNER_FIT points
# of each component separately and extrapolates with that slope, clipped to
# [SLOPE_MIN, SLOPE_MAX].  Components then extrapolate differently, so the
# ratio is no longer pinned.  A razor-thin exponential disk has
# V^2 ~ R^2 (A - ln R), i.e. a local slope near 1.5 rather than 2, which the
# fit recovers; a compact bulge tends toward -1 (Keplerian).
#
# Be honest about what this is.  Where r_c0 < R_min there is no measurement of
# the baryon profile on core scales, and NO rule creates that information.  The
# rule DETERMINES eta rather than measuring it.  That is why every descriptor
# carries eta_extrapolated / eta_fully_extrapolated flags, why the scan reports
# what fraction of eta values are extrapolation-set, and why this constant is a
# Stage 9 axis rather than a settled choice.
INNER_EXTRAP = 'powerlaw'         # 'powerlaw' | 'solid_body' | 'flat'
N_INNER_FIT = 4                   # points used for the slope fit
SLOPE_MIN, SLOPE_MAX = -1.0, 3.0  # V^2 ~ R^s, s = -1 Keplerian, s = 2 solid body

# ---- DECISION D3: require eta to be MEASURED, not extrapolated -----------
# The two-scan comparison settled DECISION D2: powerlaw and solid_body give
# IDENTICAL in-box-AND-measured counts in every cell; they differ ONLY on
# galaxies whose eta neither rule measured (r_c0 < R_min).  So the extrapolated
# points are not a systematic to be characterised, they are noise to be
# rejected.  With REQUIRE_MEASURED_ETA = True a point counts as valid only when
# r_c0 >= R_min, which makes the whole D2 axis vanish: the two rules become
# numerically indistinguishable and no INNER_EXTRAP choice affects any result.
# Set False only to reproduce the pre-fix behaviour for the write-up.
REQUIRE_MEASURED_ETA = True

# ---- Correction map validity box (set by fittingformulas.py's scaling) --
BOX_XI = (0.0, 1.0)
BOX_FB = (0.0, 0.8)
BOX_ETA = (0.1, 5.0)

# ---- DECISION B1: which of Paper 1's four fits to use ---------------
# Chebyshev total degree 5, 56 terms.  In-sample max error on the 630-point
# library is 0.640% (f_r) and 1.817% (f_rho); on the 150 held-out points it is
# 0.740% and 2.258%; restricted to Xi <= 0.1, which is the regime Paper 2 uses,
# 0.324% and 1.851%.  A 2-D refit on the 63 Xi=0 nodes alone reaches 0.04% and
# 0.24%, but the map fit is not the leading error term (the Gap E mass seam is
# ~2%), so the published map is used and the refit is left to Stage 9.
CHEB_DEGREE = 5

# ---- Cosmology, enters ONLY the (M200, c200) parameterization -------
H0_KM_S_MPC = 73.0
H0_KM_S_KPC = H0_KM_S_MPC / 1000.0
RHO_CRIT = 3.0 * H0_KM_S_KPC ** 2 / (8.0 * np.pi * G_KPC)   # Msun / kpc^3

# ---- Soliton truncation ---------------------------------------------
# DECISION C1: no truncation.  The Schive profile encloses 99.88% of its mass
# inside 5 r_c and 100.0% inside 10 r_c, so truncation buys nothing and would
# put a kink in dV/dR.  Soliton and NFW are added without excision; the
# resulting core double-count is common to the baseline and corrected models
# and therefore cancels in the bias being measured.  Stage 9 variant:
# truncate at 3.5 r_c and excise NFW inside r_c.
SOLITON_TRUNC_RC = None

# ---- DECISION C1 REVISED: piecewise soliton + NFW, not additive ------
# Was additive, V_sol^2 + V_halo^2 with no excision, on the argument that the
# core double-count cancels between arms.  Two reasons it does not.
# (a) Method alignment, the strong reason.  Khelashvili 2023 Eq. 6 and
#     Banares-Hernandez 2023 both publish piecewise with the NFW excised
#     inside the transition.  An additive uncorrected arm measures the bias of
#     a method that has no users.
# (b) Leverage.  At every parameter point an additive model has V_NFW^2 > 0
#     inside the core, so the fractional effect of the correction on V_DM^2 is
#     strictly smaller than piecewise, where that term is zero inside r_a.  The
#     fit can compensate by lowering concentration, but then the halo absorbs
#     the double-count and the two arms acquire DIFFERENT degeneracy structures
#     with the halo, which is what Paper 2 must not have.  Magnitude is
#     unquantified: settle it in Stage 5 by fitting one galaxy both ways and
#     reporting delta chi^2 and the shift in recovered parameters.
# Continuity at r_a fixes rho_n, so the halo has ONE free parameter, r_n, not
# two.  Parameter-neutral: (log10_M200, c200) -> (alpha, log10_rn).
# NOTE this introduces a soliton-halo COUPLING that the additive model did not
# have.  It is much weaker than imposing a soliton-halo relation, since alpha
# and r_n stay free, but it is not zero, and it is why the prior on r_n must be
# log-flat rather than flat in V200: Li 2020 and Khelashvili can sample V200
# flat only because their soliton-halo relation supplies the constraint that
# continuity here consumes.  State the coupling in the write-up.
HALO_MODE = 'piecewise'      # 'piecewise' | 'additive' (Stage 9 variant)
ALPHA_FIDUCIAL = 3.0         # r_a = alpha * r_c, Khelashvili Table 2

# ---- DECISION S1: keep derive_halo_scalars out of the likelihood loop ----
# derive_halo_scalars() is a 120-iteration bisection, each step evaluating
# dm_enclosed_mass, for a quantity the likelihood never reads.  Inside an MCMC
# it dominates the runtime.  Stage 5 sets this False at runtime and recomputes
# (r200, M200, c200, V200) from the posterior afterwards, which is identical
# and costs 800 evaluations instead of 5e5.  Default True preserves the
# existing --selftest and --demo behaviour byte for byte.
DERIVE_SCALARS_IN_FORWARD = True


# =====================================================================
# SECTION 1.  THE UNIT BRIDGE  (Gap A)
# =====================================================================
# Nondimensionalization of the SP system actually solved in Paper 1:
#
#     s'' = 2 (v - eps) s ,     v'' + (2/x) v' = s^2 / x^2
#
# comes from  r = L x,  Phi = V0 v,  u = r phi = U s  with
#
#     V0 = hbar^2 / (m^2 L^2)          [fixes the Schrodinger coefficient to 2]
#     U^2 = V0 / (4 pi G m)            [fixes the Poisson coefficient to 1]
#
# so that
#
#     rho(r)  = [hbar^2 / (4 pi G m^2 L^4)] (s/x)^2
#     M(<r)   = [hbar^2 / (G m^2 L)] * int_0^x s^2 dx'
#
# With the normalization s'(0) = 1 the solver has (s/x) -> 1 at the origin, so
# the central density is exactly the prefactor, and r_c = L X_C0 gives
#
#     rho_c0 = [hbar^2 / (4 pi G m^2)] X_C0^4 / r_c0^4 .
#
# The only quantity imported from Paper 1 is X_C0.  Everything below is
# arithmetic.  The literature cross-checks are asserted in selftest().

_M22_KG = 1.0e-22 * EV_J / C_MS ** 2                        # kg, for m22 = 1
K_HBAR2_OVER_GM2 = HBAR ** 2 / (GM_SUN * _M22_KG ** 2 * KPC_M)
# = hbar^2 / (G m^2)  expressed in  Msun * kpc,  for m22 = 1.  ~8.5458e7

if RHO_NORM_MODE == 'bvp':
    RHO_C_NORM = K_HBAR2_OVER_GM2 / (4.0 * np.pi) * X_C0 ** 4
elif RHO_NORM_MODE == 'literature':
    RHO_C_NORM = RHO_NORM_LITERATURE
else:
    raise ValueError("RHO_NORM_MODE must be 'bvp' or 'literature'")

# Shape integral of the Schive profile:
#   M_tot = 4 pi rho_c r_c^3 * A^-3/2 * int_0^inf t^2 (1+t^2)^-8 dt
#         = 4 pi rho_c r_c^3 * A^-3/2 * 33 pi / 4096
# The 33 pi / 4096 is exact; derivation is in _schive_shape_integral().
SCHIVE_I_INF = 33.0 * np.pi / 4096.0 / SCHIVE_A ** 1.5       # 0.92202...
SCHIVE_MASS_COEF = 4.0 * np.pi * SCHIVE_I_INF                # 11.58648

# Isolated soliton mass-radius product, Msun * kpc, for m22 = 1:
K_M_RC = SCHIVE_MASS_COEF * RHO_C_NORM                       # 2.2454e8


def rc0_from_Msol(M_sol0, m22):
    """Isolated half-density core radius in kpc.  M_sol0 * r_c0 = K / m22^2."""
    return K_M_RC / (m22 ** 2 * M_sol0)


def rhoc0_from_rc0(rc0, m22):
    """Isolated central density in Msun / kpc^3."""
    return RHO_C_NORM * m22 ** -2 * rc0 ** -4


# =====================================================================
# SECTION 2.  SCHIVE SOLITON PROFILE AND ENCLOSED MASS  (closed form)
# =====================================================================
# rho(r) = rho_c [1 + A (r/r_c)^2]^-8.   Substituting y = sqrt(A) r / r_c,
#
#   M(<r) = 4 pi rho_c r_c^3 A^-3/2 * I(y),    I(y) = int_0^y t^2 (1+t^2)^-8 dt
#
# and  t^2/(1+t^2)^8 = (1+t^2)^-7 - (1+t^2)^-8,  so  I = J_7 - J_8  with
#
#   J_1 = arctan y ,   J_{n+1} = y / (2n (1+y^2)^n) + (2n-1)/(2n) * J_n .
#
# Limits: J_7(inf) = 231 pi / 2048, J_8(inf) = 429 pi / 4096, difference
# 33 pi / 4096, which is the SCHIVE_I_INF used above.  Verified against
# quadrature in selftest().

# Three branches, because J_7 - J_8 is a cancelling difference at both ends:
#   y < 1e-2   Taylor,  I = y^3/3 - 8y^5/5 + 36y^7/7 - ...
#   1e-2..6    the J_n recursion above
#   y > 6      complement,  I = I(inf) - tail,  tail = sum_k c_k y^-(13+2k)/(13+2k)
#              with c_k = (-1)^k C(k+7,7).  Without this branch M(<r) stops being
#              strictly increasing in the outskirts at the 1e-15 level.
_SERIES_Y = 1.0e-2
_LARGE_Y = 6.0
_I_INF_T = 33.0 * np.pi / 4096.0
_TAIL_C = np.array([1.0 / 13, -8.0 / 15, 36.0 / 17, -120.0 / 19,
                    330.0 / 21, -792.0 / 23, 1716.0 / 25])


def _schive_shape_integral(y):
    """I(y) = int_0^y t^2 (1+t^2)^-8 dt, vectorized, stable over all y."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    out = np.empty_like(y)

    small = y < _SERIES_Y
    if np.any(small):
        ys = y[small]
        y2 = ys * ys
        # (1+t^2)^-8 = 1 - 8t^2 + 36t^4 - 120t^6 + ...
        out[small] = ys ** 3 * (1.0 / 3.0
                                - 8.0 / 5.0 * y2
                                + 36.0 / 7.0 * y2 ** 2
                                - 120.0 / 9.0 * y2 ** 3)

    large = y > _LARGE_Y
    if np.any(large):
        yl = y[large]
        w = 1.0 / (yl * yl)
        tail = np.zeros_like(yl)
        for c in _TAIL_C[::-1]:
            tail = tail * w + c
        out[large] = _I_INF_T - tail * yl ** -13

    mid = ~(small | large)
    if np.any(mid):
        yb = y[mid]
        one_plus = 1.0 + yb * yb
        J = np.arctan(yb)              # J_1
        pow_n = one_plus.copy()        # (1+y^2)^n with n = 1
        for n in range(1, 8):          # produce J_2 ... J_8, keep J_7
            J_next = yb / (2.0 * n * pow_n) + (2.0 * n - 1.0) / (2.0 * n) * J
            if n == 6:
                J7 = J_next            # n = 6 step yields J_7
            J = J_next
            pow_n = pow_n * one_plus
        J8 = J
        out[mid] = J7 - J8

    return out


def soliton_enclosed_mass(r, r_c, rho_c):
    """M_sol(<r) in Msun.  r, r_c in kpc, rho_c in Msun/kpc^3."""
    y = np.sqrt(SCHIVE_A) * np.asarray(r, dtype=float) / r_c
    if SOLITON_TRUNC_RC is not None:
        y = np.minimum(y, np.sqrt(SCHIVE_A) * SOLITON_TRUNC_RC)
    return 4.0 * np.pi * rho_c * r_c ** 3 * SCHIVE_A ** -1.5 * _schive_shape_integral(y)


def soliton_total_mass(r_c, rho_c):
    return SCHIVE_MASS_COEF * rho_c * r_c ** 3


def V_soliton(R, r_c, rho_c):
    """Circular velocity of the soliton, km/s."""
    R = np.asarray(R, dtype=float)
    M = soliton_enclosed_mass(R, r_c, rho_c)
    return np.sqrt(G_KPC * M / R)


# =====================================================================
# SECTION 3.  NFW OUTER HALO
# =====================================================================

def _nfw_mu(x):
    return np.log1p(x) - x / (1.0 + x)


def nfw_enclosed_mass(R, M200, c200):
    r200 = (3.0 * M200 / (4.0 * np.pi * 200.0 * RHO_CRIT)) ** (1.0 / 3.0)
    rs = r200 / c200
    return M200 * _nfw_mu(np.asarray(R, dtype=float) / rs) / _nfw_mu(c200)


def V_nfw(R, M200, c200):
    R = np.asarray(R, dtype=float)
    return np.sqrt(G_KPC * nfw_enclosed_mass(R, M200, c200) / R)


def nfw_rho_n(r_a, rho_a, r_n):
    """Continuity at r_a fixes the NFW normalization."""
    x = r_a / r_n
    return rho_a * x * (1.0 + x) ** 2


def dm_enclosed_mass(R, r_c, rho_c, alpha, r_n):
    """Piecewise soliton + NFW enclosed DM mass, Msun.

        rho = rho_sol(r)           r <  r_a
            = rho_n f_NFW(r/r_n)   r >= r_a,    r_a = alpha * r_c

    Beyond r_a the soliton is DISCARDED, not added; that is the whole point.
    r_a uses the CORRECTED r_c, so the two Paper 2 arms have different
    transition radii at the same alpha.  That is intended, not a bug.
    """
    R = np.atleast_1d(np.asarray(R, dtype=float))
    r_a = alpha * r_c
    rho_a = rho_c * (1.0 + SCHIVE_A * alpha ** 2) ** -SCHIVE_P
    rho_n = nfw_rho_n(r_a, rho_a, r_n)
    M_a = float(np.atleast_1d(soliton_enclosed_mass(r_a, r_c, rho_c))[0])
    out = soliton_enclosed_mass(R, r_c, rho_c)
    outer = R >= r_a
    if np.any(outer):
        out = np.where(outer,
                       M_a + 4.0 * np.pi * rho_n * r_n ** 3
                       * (_nfw_mu(R / r_n) - _nfw_mu(r_a / r_n)),
                       out)
    return out


def soliton_piece_mass(R, r_c, rho_c, alpha):
    """Soliton's share of the piecewise mass: saturates at r_a."""
    R = np.atleast_1d(np.asarray(R, dtype=float))
    return soliton_enclosed_mass(np.minimum(R, alpha * r_c), r_c, rho_c)


def derive_halo_scalars(r_c, rho_c, alpha, r_n, lo=1.0, hi=3000.0):
    """(r200, M200, c200, V200) derived from the piecewise profile.

    r200 solves M(<r) = (4/3) pi 200 rho_crit r^3.  Returns nans if no root in
    [lo, hi] kpc, which the caller must check rather than assume.
    """
    def f(r):
        return (float(np.atleast_1d(
            dm_enclosed_mass(r, r_c, rho_c, alpha, r_n))[0])
            - (4.0 / 3.0) * np.pi * 200.0 * RHO_CRIT * r ** 3)
    fa, fb = f(lo), f(hi)
    if not (np.isfinite(fa) and np.isfinite(fb)) or fa * fb > 0:
        return (np.nan, np.nan, np.nan, np.nan)
    a, b = lo, hi
    for _ in range(120):
        m = 0.5 * (a + b)
        fm = f(m)
        if fa * fm <= 0:
            b = m
        else:
            a, fa = m, fm
    r200 = 0.5 * (a + b)
    M200 = (4.0 / 3.0) * np.pi * 200.0 * RHO_CRIT * r200 ** 3
    return r200, M200, r200 / r_n, np.sqrt(G_KPC * M200 / r200)


# =====================================================================
# SECTION 4.  CORRECTION MAP  (Gap B)
# =====================================================================
# Exact replication of fittingformulas.py lines 13 to 33.  Two details that
# are easy to get wrong and are correctness bugs if missed:
#   1. the fit is on log-ratios, so the prediction is exp(A @ coeffs);
#   2. the eta axis is normalized in log space, not linearly.
# The coefficients are fitted once and cached to disk keyed by a hash of the
# library file, so nothing is refitted inside an MCMC loop.

def _cheb(n, x):
    if n == 0:
        return np.ones_like(x)
    if n == 1:
        return x.copy()
    a, b = np.ones_like(x), x.copy()
    for _ in range(2, n + 1):
        a, b = b, 2.0 * x * b - a
    return b


def _trips(deg):
    return [(i, j, k)
            for i in range(deg + 1)
            for j in range(deg + 1 - i)
            for k in range(deg + 1 - i - j)]


def _normalize_inputs(Xi, fb, eta):
    x1 = 2.0 * Xi - 1.0
    x2 = 2.0 * fb / BOX_FB[1] - 1.0
    x3 = (2.0 * (np.log(eta) - np.log(BOX_ETA[0]))
          / (np.log(BOX_ETA[1]) - np.log(BOX_ETA[0])) - 1.0)
    return x1, x2, x3


def _design(x1, x2, x3, tr):
    return np.column_stack([_cheb(i, x1) * _cheb(j, x2) * _cheb(k, x3)
                            for i, j, k in tr])


class CorrectionMap:
    """(Xi, f_b_core, eta) -> (f_r, f_rho), plus an in-box flag."""

    def __init__(self, library_path, degree=CHEB_DEGREE, cache=True):
        self.library_path = library_path
        self.degree = degree
        self.trips = _trips(degree)

        raw = open(library_path, 'rb').read()
        self.lib_hash = hashlib.sha256(raw).hexdigest()[:16]
        cache_path = os.path.join(os.path.dirname(os.path.abspath(library_path)),
                                  f'correction_map_deg{degree}_{self.lib_hash}.npz')

        if cache and os.path.exists(cache_path):
            z = np.load(cache_path)
            self.c_fr = z['c_fr']
            self.c_frho = z['c_frho']
            self.cached_from = cache_path
        else:
            d = np.genfromtxt(library_path, delimiter=',', skip_header=1,
                              usecols=(0, 1, 2, 3, 4))
            Xi, fb, eta, f_r, f_rho = d.T
            A = _design(*_normalize_inputs(Xi, fb, eta), self.trips)
            self.c_fr = np.linalg.lstsq(A, np.log(f_r), rcond=None)[0]
            self.c_frho = np.linalg.lstsq(A, np.log(f_rho), rcond=None)[0]
            self.cached_from = None
            if cache:
                try:
                    np.savez(cache_path, c_fr=self.c_fr, c_frho=self.c_frho)
                except OSError:
                    pass          # read-only location; refit next time

        # keep the library for the reproduction test
        self._lib = None

    def library(self):
        if self._lib is None:
            self._lib = np.genfromtxt(self.library_path, delimiter=',',
                                      skip_header=1, usecols=(0, 1, 2, 3, 4))
        return self._lib

    def __call__(self, Xi, fb, eta):
        """Returns (f_r, f_rho, in_box).  Inputs may be scalars or arrays.

        Out-of-box inputs are CLAMPED for evaluation so the caller always gets
        a finite number, and in_box is False so the likelihood can reject.
        Never trust an f_r whose in_box is False: Chebyshev extrapolation
        diverges fast outside [-1, 1].
        """
        Xi = np.atleast_1d(np.asarray(Xi, dtype=float))
        fb = np.atleast_1d(np.asarray(fb, dtype=float))
        eta = np.atleast_1d(np.asarray(eta, dtype=float))
        Xi, fb, eta = np.broadcast_arrays(Xi, fb, eta)

        in_box = ((Xi >= BOX_XI[0]) & (Xi <= BOX_XI[1])
                  & (fb >= BOX_FB[0]) & (fb <= BOX_FB[1])
                  & (eta >= BOX_ETA[0]) & (eta <= BOX_ETA[1])
                  & np.isfinite(Xi) & np.isfinite(fb) & np.isfinite(eta))

        Xic = np.clip(np.nan_to_num(Xi, nan=0.0), *BOX_XI)
        fbc = np.clip(np.nan_to_num(fb, nan=0.0), *BOX_FB)
        etac = np.clip(np.nan_to_num(eta, nan=1.0), *BOX_ETA)

        A = _design(*_normalize_inputs(Xic, fbc, etac), self.trips)
        f_r = np.exp(A @ self.c_fr)
        f_rho = np.exp(A @ self.c_frho)

        if f_r.size == 1:
            return float(f_r[0]), float(f_rho[0]), bool(in_box[0])
        return f_r, f_rho, in_box


# =====================================================================
# SECTION 5.  SPARC I/O AND BARYONS
# =====================================================================

class Galaxy:
    """One SPARC galaxy: radii, observed curve, and the three baryon terms.

    g_gas, g_disk, g_bul are SIGNED squares, |V| * V, not V^2.  V_gas is
    negative wherever there is a central HI hole (NGC7814 innermost row has
    V_gas = -0.69 km/s).  Squaring naively adds mass that is not there.
    """

    def __init__(self, name, D, R, Vobs, e_Vobs, Vgas, Vdisk, Vbul,
                 SBdisk=None, SBbul=None):
        o = np.argsort(R)
        self.name = name
        self.D = float(D)
        self.R = np.asarray(R, dtype=float)[o]
        self.Vobs = np.asarray(Vobs, dtype=float)[o]
        self.e_Vobs = np.asarray(e_Vobs, dtype=float)[o]
        self.g_gas = np.abs(Vgas)[o] * np.asarray(Vgas, dtype=float)[o]
        self.g_disk = np.abs(Vdisk)[o] * np.asarray(Vdisk, dtype=float)[o]
        self.g_bul = np.abs(Vbul)[o] * np.asarray(Vbul, dtype=float)[o]
        self.Rmin = self.R[0]
        self.Rmax = self.R[-1]
        self.s_gas = _inner_slope(self.R, self.g_gas)
        self.s_disk = _inner_slope(self.R, self.g_disk)
        self.s_bul = _inner_slope(self.R, self.g_bul)

        # ---- DECISION D4: enclosed DISK mass from surface brightness ----
        # R V^2/G is exact for a spherical bulge and WRONG for a thin disk.
        # For an exponential disk M_eff/M_true = (R/R_d)[ln(4R_d/R) - gamma - 1/2],
        # which is 0.28 at 0.1 R_d, 0.76 at 0.5 R_d, and ~1 at R_d.  In this
        # sample's regime (r_c0/R_d ~ 0.17 to 0.67) the disk mass is understated
        # by 1.1x to 2.5x.  That understates f_b,core AND, because the error is
        # radius dependent, makes the M(<r_c0)/M(<2r_c0) ratio ~30% too low, so
        # eta comes out too HIGH.  Both push toward too little compression, i.e.
        # toward a null, which is exactly what Paper 2 measures.
        # Integrating the tabulated SBdisk is exact for a thin disk:
        #   M_disk(<R) = 2 pi Y_d * 1e6 * int_0^R SBdisk(R') R' dR'
        # The 1e6 takes Lsun/pc^2 to Lsun/kpc^2 with R in kpc.  Inward of R_min,
        # Sigma is held constant, contributing pi Sigma R^2: bounded and small,
        # unlike the V^2 power-law lever.
        # Caveats for the write-up, not silently swallowed: this is the mass in
        # a CYLINDER, >= the mass in the sphere, so it slightly overestimates
        # while R V^2/G underestimates; truth is bracketed, much nearer this end.
        # Thickness z_d = 0.196 R_d^0.633 is 0.39 kpc at R_d = 3 kpc, not
        # negligible against a 0.5 kpc core.  Approximation, not zero.
        # numpy trapezoid, deliberately not scipy: this runs once per galaxy and
        # read_massmodels must not acquire a scipy dependency.
        self.SBdisk = (np.zeros_like(self.R) if SBdisk is None
                       else np.asarray(SBdisk, dtype=float)[o])
        _cum = np.concatenate([[0.0], np.cumsum(
            0.5 * (self.SBdisk[1:] * self.R[1:] + self.SBdisk[:-1] * self.R[:-1])
            * np.diff(self.R))])
        _inner = 0.5 * self.SBdisk[0] * self.Rmin ** 2
        self._Mdisk_cum = 2.0 * np.pi * 1.0e6 * (_inner + _cum)
        self.Rd = _fit_Rd(self.R, self.SBdisk)

    def _g_at(self, Rq, g, slope):
        """Interpolate one signed-square component onto arbitrary radii."""
        Rq = np.atleast_1d(np.asarray(Rq, dtype=float))
        out = np.interp(Rq, self.R, g)

        inner = Rq < self.Rmin
        if np.any(inner):
            if INNER_EXTRAP == 'flat':
                out[inner] = g[0]                                   # V^2 const
            elif INNER_EXTRAP == 'solid_body':
                out[inner] = g[0] * (Rq[inner] / self.Rmin) ** 2    # M ~ R^3
            else:
                out[inner] = g[0] * (Rq[inner] / self.Rmin) ** slope
        outer = Rq > self.Rmax
        if np.any(outer):
            out[outer] = g[-1] * self.Rmax / Rq[outer]              # Keplerian
        return out

    def V_bar_sq(self, Rq, Yd, Yb):
        """V_bar^2 in (km/s)^2.  May be slightly negative where V_gas < 0."""
        return (self._g_at(Rq, self.g_gas, self.s_gas)
                + Yd * self._g_at(Rq, self.g_disk, self.s_disk)
                + Yb * self._g_at(Rq, self.g_bul, self.s_bul))

    def V_bar(self, Rq, Yd, Yb):
        return np.sqrt(np.clip(self.V_bar_sq(Rq, Yd, Yb), 0.0, None))

    def M_disk_enclosed(self, Rq, Yd):
        """Exact thin-disk enclosed mass from the tabulated SBdisk."""
        Rq = np.atleast_1d(np.asarray(Rq, dtype=float))
        out = np.interp(Rq, self.R, self._Mdisk_cum)
        inner = Rq < self.Rmin
        if np.any(inner):
            out[inner] = np.pi * 1.0e6 * self.SBdisk[0] * Rq[inner] ** 2
        return Yd * out

    def M_bar_enclosed_old(self, Rq, Yd, Yb):
        """Superseded: R V_bar^2 / G for ALL components.  Kept for the
        M_new / M_old diagnostic and as a Stage 9 variant.  Exact only for the
        spherical bulge; understates a thin disk by 1.1x to 2.5x in this regime.
        """
        Rq = np.atleast_1d(np.asarray(Rq, dtype=float))
        return Rq * np.clip(self.V_bar_sq(Rq, Yd, Yb), 0.0, None) / G_KPC

    def M_bar_enclosed(self, Rq, Yd, Yb):
        """Disk from the SB integral; bulge and gas keep R V^2/G.

        Bulge: SPARC assumes a spherical bulge, so R V^2/G is exact.
        Gas: Sigma_gas is not tabulated in MassModels or Rotmod, so R V^2/G
        stands.  NOTE this is now internally inconsistent: SPARC derives V_gas
        from a thin disk too (Casertano 1983), so the gas term still carries the
        underestimate the disk term just had removed.  Subdominant is not the
        same as unbiased.  The selftest prints the gas share so the residual can
        be stated rather than waved at.
        The clip is applied to the TOTAL, not to the spherical part alone, so a
        central HI hole (g_gas < 0, e.g. NGC7814) still offsets the disk exactly
        as before.  Clipping the parts separately would discard that offset and
        push f_b,core high on precisely the galaxies the suite tests.
        """
        Rq = np.atleast_1d(np.asarray(Rq, dtype=float))
        sph = (Yb * self._g_at(Rq, self.g_bul, self.s_bul)
               + self._g_at(Rq, self.g_gas, self.s_gas))
        return np.clip(self.M_disk_enclosed(Rq, Yd) + Rq * sph / G_KPC,
                       0.0, None)


def read_selected(path):
    """Names from selected_galaxies.csv (the Stage 2 output), or None.

    Picks the first header field whose name looks like a galaxy identifier,
    falling back to column 0.  Returns None if the file is absent, so every
    caller degrades to the full 175.
    """
    if not path or not os.path.exists(path):
        return None
    with open(path, 'r') as fh:
        lines = [ln for ln in fh.read().splitlines() if ln.strip()]
    if not lines:
        return None
    hdr = [h.strip().strip('"').lower() for h in lines[0].split(',')]
    col = 0
    for cand in ('galaxy', 'name', 'id', 'galaxy_name', 'ID'):
        if cand in hdr:
            col = hdr.index(cand)
            break
    names = set()
    for ln in lines[1:]:
        f = ln.split(',')
        if len(f) > col:
            names.add(f[col].strip().strip('"'))
    return names or None


def _fit_Rd(R, SB):
    """Exponential scale length from ln SBdisk vs R.  Diagnostic only."""
    m = np.isfinite(SB) & (SB > 0)
    if m.sum() < 3:
        return np.nan
    s = np.polyfit(np.asarray(R)[m], np.log(np.asarray(SB)[m]), 1)[0]
    return float(-1.0 / s) if s < 0 else np.nan


def _inner_slope(R, g, n_fit=None):
    """Local log slope of a signed-square component at the inner edge.

    Fits ln|g| against ln R over the innermost n_fit points that are positive,
    which drops the negative V_gas rows of a central HI hole.  Falls back to 2
    (solid body) when there is nothing to fit, and clips to [SLOPE_MIN,
    SLOPE_MAX] so a noisy innermost point cannot produce a runaway.
    """
    n_fit = N_INNER_FIT if n_fit is None else n_fit
    n = int(min(n_fit, len(R)))
    x, y = np.asarray(R[:n], float), np.asarray(g[:n], float)
    m = np.isfinite(x) & np.isfinite(y) & (y > 0) & (x > 0)
    if m.sum() < 2 or g[0] <= 0:
        return 2.0
    sl = np.polyfit(np.log(x[m]), np.log(y[m]), 1)[0]
    if not np.isfinite(sl):
        return 2.0
    return float(np.clip(sl, SLOPE_MIN, SLOPE_MAX))


def _looks_like_data_row(tok, ncol):
    if len(tok) != ncol:
        return False
    try:
        float(tok[0])
        return False            # first field must be a NAME, not a number
    except ValueError:
        pass
    try:
        [float(t) for t in tok[1:]]
    except ValueError:
        return False
    return True


def read_massmodels(path):
    """Parse MassModels_Lelli2016c.mrt into {name: Galaxy}.

    AAS machine-readable-table format: the byte-by-byte description ends with
    a dashed rule and the data follow.  Rows are
    ID  D  R  Vobs  e_Vobs  Vgas  Vdisk  Vbul  SBdisk  SBbul   (10 fields).
    Galaxy names in SPARC contain no whitespace, so token splitting is safe;
    the dashed-rule anchor plus the numeric guard makes it safe twice.
    """
    with open(path, 'r') as fh:
        lines = fh.read().splitlines()

    start = 0
    for i, ln in enumerate(lines):
        if ln.startswith('---'):
            start = i + 1

    rows = {}
    for ln in lines[start:]:
        tok = ln.split()
        if not _looks_like_data_row(tok, 10):
            continue
        name = tok[0]
        vals = [float(t) for t in tok[1:]]
        rows.setdefault(name, []).append(vals)

    if not rows:
        raise RuntimeError(f'no data rows parsed from {path}')

    gals = {}
    for name, v in rows.items():
        a = np.array(v)
        gals[name] = Galaxy(name, a[0, 0], a[:, 1], a[:, 2], a[:, 3],
                            a[:, 4], a[:, 5], a[:, 6], a[:, 7], a[:, 8])
    return gals


# =====================================================================
# SECTION 6.  MAP DESCRIPTORS FROM A REAL GALAXY  (Gap D)
# =====================================================================
# A Plummer sphere of scale a = eta * r_c0 has
#     M(<r) = M_tot r^3 / (r^2 + a^2)^{3/2}
# so with k = PLUMMER_MATCH_FACTOR the enclosed-mass ratio between r_c0 and
# k r_c0 is
#     ratio(eta) = k^-3 [ (k^2 + eta^2) / (1 + eta^2) ]^{3/2}
# strictly decreasing in eta, hence uniquely invertible:
#     q = (k^3 ratio)^{2/3},    eta^2 = (k^2 - q) / (q - 1) .
# Range for k = 2: ratio in (1/8, 1); the box eta in [0.1, 5] maps to
# ratio in [0.14725, 0.98892].  A galaxy outside that window is telling you its
# baryon profile is not Plummer-like.  Record it, do not silently clamp.

_K = PLUMMER_MATCH_FACTOR
RATIO_AT_ETA_MIN = _K ** -3 * ((_K ** 2 + BOX_ETA[0] ** 2) / (1.0 + BOX_ETA[0] ** 2)) ** 1.5
RATIO_AT_ETA_MAX = _K ** -3 * ((_K ** 2 + BOX_ETA[1] ** 2) / (1.0 + BOX_ETA[1] ** 2)) ** 1.5


def plummer_ratio(eta, k=PLUMMER_MATCH_FACTOR):
    eta = np.asarray(eta, dtype=float)
    return k ** -3 * ((k ** 2 + eta ** 2) / (1.0 + eta ** 2)) ** 1.5


def eta_from_ratio(ratio, k=PLUMMER_MATCH_FACTOR):
    """Invert plummer_ratio.  Returns nan outside (k^-3, 1)."""
    ratio = np.atleast_1d(np.asarray(ratio, dtype=float))
    q = (k ** 3 * ratio) ** (2.0 / 3.0)
    bad = ~np.isfinite(q) | (q <= 1.0) | (q >= k ** 2)
    with np.errstate(invalid='ignore', divide='ignore'):
        eta = np.sqrt((k ** 2 - q) / (q - 1.0))
    eta = np.where(bad, np.nan, eta)
    return float(eta[0]) if eta.size == 1 else eta


def map_descriptors(gal, M_sol0, rc0, Yd, Yb):
    """(f_b_core, eta) for this galaxy at these trial parameters.

    Neither is a per-galaxy constant.  r_c0 depends on M_sol0 and m22, so both
    descriptors are recomputed at every MCMC step.
    """
    k = PLUMMER_MATCH_FACTOR
    M1 = float(gal.M_bar_enclosed(rc0, Yd, Yb)[0])
    M2 = float(gal.M_bar_enclosed(k * rc0, Yd, Yb)[0])

    fb = M1 / M_sol0

    if not np.isfinite(M2) or M2 <= 0.0:
        return fb, np.nan, np.nan
    ratio = M1 / M2
    return fb, eta_from_ratio(ratio, k), ratio


def descriptor_provenance(gal, rc0):
    """Provenance of the two Plummer matching radii.

    (inner_extrapolated, fully_extrapolated, outer_extrapolated)

    outer: k*r_c0 > R_max, so the OUTER match falls off the end of the data.
    FLAG, not a rejection.  Beyond R_max the code holds M constant (V^2 ~ 1/R),
    which is the correct asymptote once the baryons run out, unlike the inward
    rule which invents information.  The real risk is that SPARC curves often
    stop before the HI disk does, so M(R_max) is a lower bound, the ratio comes
    out too high, and eta is inferred too LOW, i.e. too MUCH compression.  That
    is opposite in sign to the disk-mass bias of the next patch, so count it and
    let the two be compared, do not auto-reject.
    """
    k = PLUMMER_MATCH_FACTOR
    return (bool(rc0 < gal.Rmin),
            bool(k * rc0 < gal.Rmin),
            bool(k * rc0 > gal.Rmax))


# =====================================================================
# SECTION 7.  THE FORWARD MODEL (Stage 4)
# =====================================================================

PARAM_NAMES = ('m22', 'log10_Msol0', 'alpha', 'log10_rn', 'Yd', 'Yb')
# M200, c200, V200 are now DERIVED via derive_halo_scalars, not sampled.
# Prior for Stage 5: alpha uniform [1, 7]; log10_rn log-flat over
# r_n in [0.1, 100] kpc.  Do NOT sample V200 flat here; see the C1 note.
# m22 is GLOBAL, shared by all 66 galaxies.  The other five are per-galaxy.
# That asymmetry is what turns Stage 7 / Stage 8 into a consistency test
# rather than 66 unrelated fits.


def forward_model(gal, theta, cmap, apply_correction=True, R=None):
    """V_model at the observed radii.

    Parameters
    ----------
    gal   : Galaxy
    theta : dict with keys PARAM_NAMES
    cmap  : CorrectionMap
    apply_correction : if False, use the uncorrected isolated profile.  This is
        the baseline arm of the Paper 2 comparison; f_r = f_rho = 1.
    R     : radii in kpc; defaults to gal.R

    Returns a dict.  Always check result['valid'] before using V_model.
    """
    m22 = float(theta['m22'])
    M_sol0 = 10.0 ** float(theta['log10_Msol0'])
    alpha = float(theta.get('alpha', ALPHA_FIDUCIAL))
    r_n = 10.0 ** float(theta['log10_rn'])
    Yd = float(theta['Yd'])
    Yb = float(theta['Yb'])

    R = gal.R if R is None else np.atleast_1d(np.asarray(R, dtype=float))

    # --- 1. isolated core, set purely by (m22, M_sol0) ---------------
    rc0 = rc0_from_Msol(M_sol0, m22)
    rhoc0 = rhoc0_from_rc0(rc0, m22)

    # --- 2. descriptors at this trial point --------------------------
    fb_core, eta, ratio = map_descriptors(gal, M_sol0, rc0, Yd, Yb)
    eta_extrap, eta_full_extrap, eta_outer_extrap = descriptor_provenance(gal, rc0)

    # --- 3. correction map -------------------------------------------
    Xi = 0.0        # DECISION: fixed by the Stage 3 result, not a shortcut
    eta_measured = (not eta_extrap) or (not REQUIRE_MEASURED_ETA)
    if apply_correction:
        f_r, f_rho, in_box = cmap(Xi, fb_core, eta if np.isfinite(eta) else np.nan)
    else:
        f_r, f_rho = 1.0, 1.0
        # DECISION S2: the corrected arm rejects eta outside the library box
        # through cmap().  The uncorrected arm must use the IDENTICAL
        # admissible region.  Otherwise the two Paper 2 arms explore different
        # parameter volumes and Stage 8 cannot separate "the correction changed
        # the fit" from "the correction changed what was allowed", which is the
        # whole measurement.
        in_box = (BOX_FB[0] <= fb_core <= BOX_FB[1]
                  and np.isfinite(eta)
                  and BOX_ETA[0] <= eta <= BOX_ETA[1])
    in_box = bool(in_box and eta_measured)

    # --- 4. corrected core -------------------------------------------
    r_c = f_r * rc0
    rho_c = f_rho * rhoc0

    # Free per-step fidelity monitor.  The map was built at fixed soliton mass,
    # so a faithful two-scalar reconstruction must satisfy f_rho * f_r^3 ~ 1.
    # Over the Xi = 0 library this holds to 5% for eta >= 0.5 and fails badly
    # at eta = 0.1 (down to 0.41), exactly where the Stage 3 check found
    # V_rms errors of 17%.  Track it; it costs nothing.
    mass_closure = f_rho * f_r ** 3

    # --- 5. velocity components --------------------------------------
    V_bar_sq = np.clip(gal.V_bar_sq(R, Yd, Yb), 0.0, None)
    if HALO_MODE == 'piecewise':
        M_sol_p = soliton_piece_mass(R, r_c, rho_c, alpha)
        M_dm = dm_enclosed_mass(R, r_c, rho_c, alpha, r_n)
        V_sol = np.sqrt(G_KPC * M_sol_p / R)
        V_halo = np.sqrt(G_KPC * np.clip(M_dm - M_sol_p, 0.0, None) / R)
    else:
        V_sol = V_soliton(R, r_c, rho_c)
        V_halo = V_nfw(R, 10.0 ** float(theta['log10_M200']),
                       float(theta['c200']))
    V_model = np.sqrt(V_bar_sq + V_sol ** 2 + V_halo ** 2)

    valid = bool(in_box
                 and np.isfinite(rc0) and rc0 > 0
                 and np.all(np.isfinite(V_model)))

    return {
        'R': R,
        'V_model': V_model,
        'V_bar': np.sqrt(V_bar_sq),
        'V_sol': V_sol,
        'V_halo': V_halo,
        'valid': valid,
        'in_box': bool(in_box),
        'diag': {
            'rc0_kpc': rc0,
            'rhoc0': rhoc0,
            'fb_core': fb_core,
            'eta': eta,
            'mass_ratio': ratio,
            'f_r': f_r,
            'f_rho': f_rho,
            'rc_kpc': r_c,
            'rhoc': rho_c,
            'M_sol_reconstructed': soliton_total_mass(r_c, rho_c),
            'mass_closure': mass_closure,
            'rc0_below_Rmin': bool(rc0 < gal.Rmin),
            'r_a_kpc': alpha * r_c,
            'halo_scalars': (derive_halo_scalars(r_c, rho_c, alpha, r_n)
                             if HALO_MODE == 'piecewise'
                             and DERIVE_SCALARS_IN_FORWARD else None),
            'eta_extrapolated': eta_extrap,
            'eta_fully_extrapolated': eta_full_extrap,
            'eta_outer_extrapolated': eta_outer_extrap,
            'inner_slopes': (gal.s_gas, gal.s_disk, gal.s_bul),
            'Rd_kpc': gal.Rd,
            'rc0_over_Rd': rc0 / gal.Rd if np.isfinite(gal.Rd) else np.nan,
        },
    }


def close_halo(gal, theta, cmap, alpha=ALPHA_FIDUCIAL, lo=-1.0, hi=2.5):
    """Pick log10 M200 so V_model equals V_obs at the OUTERMOST radius.

    A one-point algebraic closure at fixed c200, not a fit: there is no
    likelihood, no free parameter left over, and no data used beyond the last
    point.  It exists so the demo figure shows a model of the right size
    instead of an arbitrary halo.  V_model(R_max) is monotone in M200, so
    plain bisection is enough and needs no scipy.
    """
    th = dict(theta)
    target = float(gal.Vobs[-1])
    R = np.array([gal.Rmax])

    def v_at(lrn):
        th['log10_rn'] = lrn
        th['alpha'] = alpha
        return float(forward_model(gal, th, cmap, R=R)['V_model'][0])

    # SATURATION WARNING.  For r_n >> R_max the NFW piece approaches
    # rho ~ rho_sol(r_a) r_a / r, independent of r_n, so V_model(R_max)
    # flattens; for r_n << r_a it flattens the other way.  V is monotone
    # increasing in r_n BETWEEN those plateaus, so bisection is safe, but the
    # target can fall outside the achievable range and the endpoint is then
    # returned.  This is exactly why a V200-flat prior cannot be assumed
    # monotone in r_n without checking.

    if v_at(lo) >= target:            # baryons + soliton already overshoot
        return lo, alpha
    if v_at(hi) <= target:
        return hi, alpha
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if v_at(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), alpha


# =====================================================================
# SECTION 8.  ACCEPTANCE TESTS
# =====================================================================

class _T:
    def __init__(self):
        self.n = 0
        self.fail = 0

    def check(self, label, cond, detail=''):
        self.n += 1
        ok = bool(cond)
        if not ok:
            self.fail += 1
        print(f'  [{"PASS" if ok else "FAIL"}] {label}' + (f'   {detail}' if detail else ''))

    def skip(self, label, why):
        print(f'  [SKIP] {label}   {why}')


def selftest(library_path, massmodels_path, selected_path=None):
    from scipy.integrate import quad

    t = _T()
    print('=' * 74)
    print('  DERIVED CONSTANTS')
    print('=' * 74)
    print(f'  G                    = {G_KPC:.9e} kpc (km/s)^2 / Msun')
    print(f'  hbar^2/(G m^2)       = {K_HBAR2_OVER_GM2:.6e} Msun kpc   (m22 = 1)')
    print(f'  X_C0                 = {X_C0}')
    print(f'  rho_c normalization  = {RHO_C_NORM:.6e} Msun/kpc^3   (mode = {RHO_NORM_MODE})')
    print(f'  Schive mass coeff    = {SCHIVE_MASS_COEF:.6f}   (M_tot = C rho_c r_c^3)')
    print(f'  M_sol0 * r_c0        = {K_M_RC:.6e} Msun kpc      (m22 = 1)')
    print(f'  rho_crit             = {RHO_CRIT:.4f} Msun/kpc^3  (H0 = {H0_KM_S_MPC})')
    print(f'  ratio window for eta in [0.1, 5] = [{RATIO_AT_ETA_MAX:.5f}, {RATIO_AT_ETA_MIN:.5f}]')

    print()
    print('=' * 74)
    print('  A.  UNIT BRIDGE vs LITERATURE')
    print('=' * 74)
    t.check('rho_c norm within 3% of Schive 1.9e7',
            abs(RHO_C_NORM / 1.9e7 - 1.0) < 0.03,
            f'{RHO_C_NORM:.4e} vs 1.90e7, offset {100*(RHO_C_NORM/1.9e7-1):+.2f}%')
    if CALIB_MU0 is None or CALIB_XC0 is None:
        t.skip('unit bridge vs recorded BVP calibration',
               'CALIB_MU0 / CALIB_XC0 unset; run --calibrate once and record them')
    else:
        t.check('recorded x_c0 matches the hard-coded X_C0',
                abs(CALIB_XC0 / X_C0 - 1) < 1e-3,
                f'{CALIB_XC0:.9f} vs {X_C0:.9f}  (calibrated {CALIB_DATE})')
        _bridge = K_HBAR2_OVER_GM2 * CALIB_MU0 * CALIB_XC0
        t.check('analytic M*r_c matches the BVP-measured bridge within 5%',
                abs(K_M_RC / _bridge - 1) < 0.05,
                f'{K_M_RC:.4e} vs {_bridge:.4e}, seam {100*(K_M_RC/_bridge-1):+.2f}%')
    t.check('M(<r_c)/M_tot = 0.25 as quoted for the Schive core radius',
            abs(_schive_shape_integral(np.sqrt(SCHIVE_A))[0]
                / (33 * np.pi / 4096) - 0.2408) < 0.002,
            f'{float(_schive_shape_integral(np.sqrt(SCHIVE_A))[0]/(33*np.pi/4096)):.5f}')
    mu0_implied = SCHIVE_MASS_COEF * RHO_C_NORM / K_HBAR2_OVER_GM2 / X_C0
    print(f'  ... Schive-shape implies BVP mass integral mu0 = {mu0_implied:.6f}.')
    print('      Run --calibrate to measure the true mu0; the difference is the')
    print('      Gap E seam and belongs in the paper as a stated limitation.')

    print()
    print('=' * 74)
    print('  B.  SOLITON PROFILE')
    print('=' * 74)
    f = lambda tt: tt ** 2 * (1 + tt ** 2) ** -8
    # quad cannot be trusted past y ~ 30: the integrand is concentrated near 0
    # and the adaptive rule misses it, so the comparison stops there.
    ys = np.array([1e-6, 1e-4, 1e-3, 5e-3, 0.02, 0.3, 1.0, 3.0, 5.9, 6.1, 12.0, 30.0])
    ref = np.array([quad(f, 0, yy, limit=400)[0] for yy in ys])
    got = _schive_shape_integral(ys)
    rel = np.abs(got / ref - 1.0)
    t.check('closed-form I(y) matches quadrature across all three branches',
            rel.max() < 1e-9, f'max rel err {rel.max():.2e}')
    t.check('I(inf) = 33 pi / 4096 exactly',
            abs(_schive_shape_integral(1e8)[0] / (33 * np.pi / 4096) - 1) < 1e-9)

    r_c, rho_c = 0.8, 5.0e7
    rr = np.geomspace(1e-3, 500.0, 4000)
    M = soliton_enclosed_mass(rr, r_c, rho_c)
    inner = rr < 20.0 * r_c
    t.check('M_sol(<r) strictly increasing out to 20 r_c',
            np.all(np.diff(M[inner]) > 0))
    t.check('M_sol(<r) non-decreasing everywhere', np.all(np.diff(M) >= 0.0))
    t.check('M_sol(inf) = C rho_c r_c^3',
            abs(M[-1] / soliton_total_mass(r_c, rho_c) - 1) < 1e-6)

    M_sol0, m22 = 3.0e8, 1.0
    rc0 = rc0_from_Msol(M_sol0, m22)
    t.check('round trip M_sol0 -> r_c0 -> total mass of the profile',
            abs(soliton_total_mass(rc0, rhoc0_from_rc0(rc0, m22)) / M_sol0 - 1) < 1e-9,
            f'r_c0 = {rc0:.4f} kpc')

    Vs = V_soliton(rr, r_c, rho_c)
    rpk = rr[np.argmax(Vs)] / r_c
    t.check('V_sol peaks near 1.9 r_c', 1.5 < rpk < 2.5, f'peak at {rpk:.3f} r_c')
    t.check('V_sol declines outside the peak', Vs[-1] < 0.2 * Vs.max())

    for m in (0.1, 1.0, 10.0):
        for lM in (7.0, 8.5, 10.0):
            rc = rc0_from_Msol(10 ** lM, m)
            print(f'  ... m22={m:<5} log10 M_sol0={lM:<5} -> r_c0 = {rc:10.4f} kpc')
    t.check('r_c0 in 0.1 to 5 kpc for m22 = 1, log10 M_sol0 in [7.7, 9.3]',
            0.1 < rc0_from_Msol(10 ** 9.3, 1.0) and rc0_from_Msol(10 ** 7.7, 1.0) < 5.0,
            f'{rc0_from_Msol(10 ** 9.3, 1.0):.3f} to {rc0_from_Msol(10 ** 7.7, 1.0):.3f} kpc')

    print()
    print('=' * 74)
    print('  C.  CORRECTION MAP')
    print('=' * 74)
    cmap = CorrectionMap(library_path)
    lib = cmap.library()
    Xi, fb, eta, f_r, f_rho = lib.T
    p_r, p_rho, ib = cmap(Xi, fb, eta)
    e_r = np.abs(p_r / f_r - 1) * 100
    e_p = np.abs(p_rho / f_rho - 1) * 100
    t.check('reproduces all 630 library nodes',
            len(lib) == 630 and np.all(ib),
            f'{len(lib)} rows, all in box')
    t.check('f_r   max error below 1%',
            e_r.max() < 1.0, f'max {e_r.max():.3f}%  p95 {np.percentile(e_r,95):.3f}%')
    t.check('f_rho max error below 3%',
            e_p.max() < 3.0, f'max {e_p.max():.3f}%  p95 {np.percentile(e_p,95):.3f}%')
    m0 = Xi == 0.0
    print(f'  ... Xi = 0 slice ({m0.sum()} nodes): f_r max {e_r[m0].max():.3f}%, '
          f'f_rho max {e_p[m0].max():.3f}%   <- the regime Paper 2 uses')

    z = (fb == 0.0) & (Xi == 0.0)      # both, otherwise the SMBH is deforming it
    t.check('f_b -> 0 at Xi = 0 gives f_r -> 1 and f_rho -> 1 within the fit error',
            np.abs(p_r[z] - 1).max() < 0.02 and np.abs(p_rho[z] - 1).max() < 0.02,
            f'worst over the {z.sum()} (Xi, f_b) = (0, 0) nodes: '
            f'f_r {np.abs(p_r[z]-1).max()*100:.3f}%, f_rho {np.abs(p_rho[z]-1).max()*100:.3f}%')
    print('      NOTE: the map does not return exactly 1 at (Xi, f_b) = (0, 0), where')
    print('      the answer is known exactly.  In fact these trivial nodes carry the')
    print('      LARGEST errors in the whole Xi = 0 slice, because nothing in the')
    print('      unconstrained least squares pins ln f = 0 there.  No SPARC galaxy has')
    print('      f_b exactly 0, so this does not bias the fits, but it is a real and')
    print('      cheap-to-fix property: constraining sum_ij c_ijk (-1)^(i+j) = 0 for')
    print('      each k would force the limit exactly.  Left alone here because it')
    print('      would modify the published Paper 1 map; flag it in the write-up.')

    _, _, ok_hi = cmap(0.0, 1.5, 1.0)
    _, _, ok_eta = cmap(0.0, 0.3, 12.0)
    _, _, ok_nan = cmap(0.0, np.nan, 1.0)
    t.check('out-of-box f_b flagged', not ok_hi)
    t.check('out-of-box eta flagged', not ok_eta)
    t.check('nan input flagged', not ok_nan)

    mc = f_rho[m0] * f_r[m0] ** 3
    em = eta[m0]
    print('  ... mass closure f_rho f_r^3 on the Xi = 0 slice, by eta:')
    for e in np.unique(em):
        cc = mc[em == e]
        print(f'        eta = {e:<4} closure in [{cc.min():.4f}, {cc.max():.4f}]'
              f'   worst {100*np.abs(cc-1).max():5.1f}%')
    band = (em >= 1.0) & (em <= 1.5)
    t.check('mass closure within 5% for eta in [1, 1.5]',
            np.all(np.abs(mc[band] - 1) < 0.05),
            f'worst {100*np.abs(mc[band]-1).max():.1f}%')

    print()
    print('=' * 74)
    print('  D.  PLUMMER DESCRIPTOR INVERSION')
    print('=' * 74)
    ee = np.geomspace(0.1, 5.0, 200)
    back = eta_from_ratio(plummer_ratio(ee))
    t.check('eta -> ratio -> eta round trip over the whole box',
            np.nanmax(np.abs(back / ee - 1)) < 1e-9,
            f'max rel err {np.nanmax(np.abs(back/ee-1)):.2e}')
    t.check('ratio strictly decreasing in eta', np.all(np.diff(plummer_ratio(ee)) < 0))
    exact = lambda e: 0.125 * ((4.0 + e * e) / (1.0 + e * e)) ** 1.5
    t.check('ratio matches the closed form at the box edges',
            abs(plummer_ratio(0.1) - exact(0.1)) < 1e-14
            and abs(plummer_ratio(5.0) - exact(5.0)) < 1e-14,
            f'eta=0.1 -> {plummer_ratio(0.1):.6f}, eta=5 -> {plummer_ratio(5.0):.6f}')
    t.check('eta -> 0 limit is 1', abs(plummer_ratio(1e-8) - 1.0) < 1e-14)
    t.check('eta -> inf limit is 1/k^3', abs(plummer_ratio(1e8) - 0.125) < 1e-12)
    t.check('ratio below 1/8 rejected', not np.isfinite(eta_from_ratio(0.12)))
    t.check('ratio above 1 rejected', not np.isfinite(eta_from_ratio(1.01)))

    print()
    print('=' * 74)
    print('  D2.  INNER EXTRAPOLATION (DECISION D2)')
    print('=' * 74)
    global INNER_EXTRAP
    _saved = INNER_EXTRAP

    # synthetic galaxy: pure disk with g_disk = c R^p exactly, R_min = 2 kpc,
    # so both matching radii below sit entirely in the extrapolated region.
    p_true = 1.5
    Rs = np.linspace(2.0, 10.0, 12)
    gd = 300.0 * Rs ** p_true
    # The power law goes in the BULGE, not the disk.  After DECISION D4 the
    # disk's enclosed mass comes from the SB integral and never touches
    # INNER_EXTRAP, so a disk-based synthetic would test nothing (and with
    # SBdisk absent would return zero mass and fail outright).  Bulge and gas
    # are the components the rule still governs.  R V^2/G is exact for a
    # sphere, and g_bul ~ R^p gives enclosed mass ~ R^(1+p), so both analytic
    # targets below, 2^-(1+p) and 1/8, are unchanged.
    syn = Galaxy('SYN', 10.0, Rs, np.sqrt(0.5 * gd) * 1.6, np.full_like(Rs, 3.0),
                 np.zeros_like(Rs), np.zeros_like(Rs), np.sqrt(gd))
    t.check('inner slope recovered from a known power law',
            abs(syn.s_bul - p_true) < 1e-8, f'fitted {syn.s_bul:.6f}, true {p_true}')

    rc_test = 0.2
    INNER_EXTRAP = 'powerlaw'
    _, eta_pl, ratio_pl = map_descriptors(syn, 1.0e8, rc_test, 0.5, 0.7)
    t.check('powerlaw ratio matches the analytic 2^-(1+p)',
            abs(ratio_pl - 2.0 ** -(1.0 + p_true)) < 1e-10,
            f'{ratio_pl:.6f} vs {2.0 ** -(1.0 + p_true):.6f}')
    t.check('powerlaw yields a finite eta where solid_body cannot',
            np.isfinite(eta_pl), f'eta = {eta_pl:.4f}')

    INNER_EXTRAP = 'solid_body'
    _, eta_sb, ratio_sb = map_descriptors(syn, 1.0e8, rc_test, 0.5, 0.7)
    t.check('solid_body pins the ratio at exactly 1/8 and rejects eta',
            abs(ratio_sb - 0.125) < 1e-12 and not np.isfinite(eta_sb),
            f'ratio {ratio_sb:.6f}, eta {eta_sb}')
    print('      That is the NGC2841 failure reproduced in three lines: under')
    print('      solid_body an all-extrapolated pair is degenerate by construction.')
    print(f'      DECISION D3: REQUIRE_MEASURED_ETA = {REQUIRE_MEASURED_ETA}.  With it')
    print('      True, both of the above are rejected as invalid regardless of rule,')
    print('      so INNER_EXTRAP cannot affect any Stage 5 count.  Verifying:')
    INNER_EXTRAP = _saved
    print(f'      active setting restored to INNER_EXTRAP = {INNER_EXTRAP}')

    _, _, ox_far = descriptor_provenance(syn, 10.0 * syn.Rmax)
    _, _, ox_near = descriptor_provenance(syn, 0.5 * syn.Rmin)
    t.check('outer-extrapolation flag fires iff 2*r_c0 > R_max',
            ox_far and not ox_near, f'far={ox_far}, near={ox_near}')

    if REQUIRE_MEASURED_ETA:
        # a core well inside R_min must be invalid under every inner rule
        rc_in = 0.2 * syn.Rmin
        Msol_in = K_M_RC / (1.0 ** 2 * rc_in)
        th_in = dict(m22=1.0, log10_Msol0=np.log10(Msol_in),
                     log10_rn=1.0, alpha=ALPHA_FIDUCIAL, Yd=0.5, Yb=0.7)
        vb = {}
        for rule in ('powerlaw', 'solid_body', 'flat'):
            INNER_EXTRAP = rule
            vb[rule] = forward_model(syn, th_in, cmap)['in_box']
        INNER_EXTRAP = _saved
        t.check('a sub-R_min core is invalid under all three inner rules',
                vb['powerlaw'] == vb['solid_body'] == vb['flat'] == False,
                f'{vb}')

    print()
    print('=' * 74)
    print('  D3.  DISK MASS FROM SURFACE BRIGHTNESS (DECISION D4)')
    print('=' * 74)
    Rd_t, S0_t = 2.5, 300.0
    Rs2 = np.geomspace(1e-3 * Rd_t, 8 * Rd_t, 4000)
    SBt = S0_t * np.exp(-Rs2 / Rd_t)
    syn2 = Galaxy('SYNDISK', 10.0, Rs2, np.ones_like(Rs2), np.ones_like(Rs2),
                  np.zeros_like(Rs2), np.zeros_like(Rs2), np.zeros_like(Rs2), SBt)
    xs = np.array([0.2, 0.5, 1.0, 2.0, 4.0]) * Rd_t
    got = syn2.M_disk_enclosed(xs, 1.0)
    want = (2 * np.pi * 1e6 * S0_t * Rd_t ** 2
            * (1 - (1 + xs / Rd_t) * np.exp(-xs / Rd_t)))
    rel = np.abs(got / want - 1).max()
    # tolerance 1e-5, not 1e-6: the 4000-point geomspace has a 0.225% relative
    # step, so trapezoid error is ~4e-7 and 1e-6 would leave only 2.4x margin
    # on a test whose whole job is catching a factor of two.
    t.check('M_disk matches 2 pi Sigma0 Rd^2 [1-(1+x)exp(-x)]',
            rel < 1e-5, f'max rel err {rel:.2e}   (2 pi, not pi)')
    t.check('Rd recovered from the SB profile',
            abs(syn2.Rd / Rd_t - 1) < 1e-6, f'fitted {syn2.Rd:.6f} vs {Rd_t}')

    print()
    print('=' * 74)
    print('  E.  NFW')
    print('=' * 74)
    M200, c200 = 1.0e12, 10.0
    r200 = (3 * M200 / (4 * np.pi * 200 * RHO_CRIT)) ** (1 / 3)
    Mh = nfw_enclosed_mass(rr, M200, c200)
    t.check('M_NFW(<r) strictly increasing', np.all(np.diff(Mh) > 0))
    t.check('M_NFW(r200) = M200', abs(nfw_enclosed_mass(r200, M200, c200) / M200 - 1) < 1e-10,
            f'r200 = {r200:.2f} kpc')
    t.check('V_NFW -> 0 at the centre', V_nfw(1e-4, M200, c200) < 1.0)
    t.check('V200 = 10 H0 r200',
            abs(V_nfw(r200, M200, c200) / (10 * H0_KM_S_KPC * r200) - 1) < 1e-10)

    print()
    print('=' * 74)
    print('  E2.  PIECEWISE SOLITON + NFW (DECISION C1 REVISED)')
    print('=' * 74)
    rc_p, rhoc_p, al_p, rn_p = 0.8, 5.0e8, 3.0, 12.0
    r_a = al_p * rc_p
    eps = 1e-6 * r_a
    # M is continuous, NOT constant: across +/- eps it must grow by the shell
    # mass 4 pi r_a^2 rho(r_a) * 2 eps.  The previous version of this test
    # demanded constancy and failed on the gradient, which is physics, not a
    # seam.  Test the increment against its analytic value instead: that
    # detects a spurious jump AND checks the density at the seam.
    Mm = float(dm_enclosed_mass(r_a - eps, rc_p, rhoc_p, al_p, rn_p)[0])
    Mp = float(dm_enclosed_mass(r_a + eps, rc_p, rhoc_p, al_p, rn_p)[0])
    rho_a_p = rhoc_p * (1.0 + SCHIVE_A * al_p ** 2) ** -SCHIVE_P
    dM_pred = 2.0 * eps * 4.0 * np.pi * r_a ** 2 * rho_a_p
    t.check('no spurious mass jump at r_a (increment = 4 pi r^2 rho dr)',
            abs((Mp - Mm) / dM_pred - 1) < 1e-4,
            f'observed {Mp - Mm:.3f} vs predicted {dM_pred:.3f} Msun')
    # density continuity analytically, not by finite difference
    _x = r_a / rn_p
    _rho_out = nfw_rho_n(r_a, rho_a_p, rn_p) / (_x * (1.0 + _x) ** 2)
    t.check('rho continuous at r_a to machine precision',
            abs(_rho_out / rho_a_p - 1) < 1e-12,
            f'{rho_a_p:.8e} vs {_rho_out:.8e}')
    rr_p = np.geomspace(1e-2, 300.0, 3000)
    Mp_all = dm_enclosed_mass(rr_p, rc_p, rhoc_p, al_p, rn_p)
    t.check('M_DM strictly increasing across r_a', np.all(np.diff(Mp_all) > 0))
    big = dm_enclosed_mass(rr_p, rc_p, rhoc_p, 1e4, rn_p)
    t.check('alpha huge reduces to the pure soliton',
            np.allclose(big, soliton_enclosed_mass(rr_p, rc_p, rhoc_p), rtol=1e-12))
    r2, M2, c2, V2 = derive_halo_scalars(rc_p, rhoc_p, al_p, rn_p)
    t.check('derived V200 = 10 H0 r200',
            np.isfinite(r2) and abs(V2 / (10 * H0_KM_S_KPC * r2) - 1) < 1e-9,
            f'r200={r2:.2f} kpc  M200={M2:.3e}  c200={c2:.2f}  V200={V2:.1f}')
    t.check('derived M200 matches the 200 rho_crit definition',
            abs(M2 / ((4/3) * np.pi * 200 * RHO_CRIT * r2 ** 3) - 1) < 1e-12)

    print()
    print('=' * 74)
    print('  F.  SPARC DATA AND ASSEMBLED MODEL')
    print('=' * 74)
    if not os.path.exists(massmodels_path):
        t.skip('all SPARC tests', f'not found: {massmodels_path}')
        print()
        print(f'  {t.n - t.fail} / {t.n} passed, {t.fail} failed  (SPARC tests skipped)')
        return t.fail

    gals = read_massmodels(massmodels_path)
    nrow = sum(len(g.R) for g in gals.values())
    selected = read_selected(selected_path)
    if selected:
        print(f'  ... using Stage 2 selection from {selected_path}: {len(selected)} galaxies')
    else:
        print('  ... no selected_galaxies.csv found; assertions fall back to all 175')
    t.check('parsed 175 galaxies / 3391 rows from MassModels_Lelli2016c.mrt',
            len(gals) == 175 and nrow == 3391,
            f'{len(gals)} galaxies, {nrow} rows'
            + ('' if len(gals) == 175 else '   <- wrong file, or parser drifted'))

    t.check('NGC7814 innermost V_gas is negative and enters signed',
            'NGC7814' in gals and gals['NGC7814'].g_gas[0] < 0,
            f"g_gas[0] = {gals['NGC7814'].g_gas[0]:.4f} (km/s)^2" if 'NGC7814' in gals else '')

    Yd, Yb = 0.5, 0.7
    ratios = {}
    for nm, g in gals.items():
        vb = g.V_bar(g.R[-1], Yd, Yb)[0]
        ratios[nm] = vb / g.Vobs[-1] if g.Vobs[-1] > 0 else np.inf

    # Over all 175 this is INFORMATIONAL, not a pass/fail.  At a fixed
    # Upsilon_d = 0.5 with no freedom to lower it, a handful of SPARC galaxies
    # legitimately overshoot: Q = 3 objects have major asymmetries and strong
    # non-circular motions and are not suited to dynamical modelling, and the
    # literature's own rotation-curve fits fail on some of them.  The assertion
    # is therefore made over the Stage 2 selection, which is what Paper 2 uses.
    over = sorted([n for n, r in ratios.items() if r >= 1.0],
                  key=lambda n: -ratios[n])
    if over:
        print(f'  ... {len(over)}/{len(gals)} galaxies have V_bar >= V_obs at R_max '
              f'with Yd=0.5, Yb=0.7:')
        for n in over[:8]:
            print(f'        {n:<12} ratio {ratios[n]:.3f}')
        print('      Expected for low-quality objects at fixed Upsilon; check they')
        print('      are outside your selection rather than assuming a code bug.')

    sel = selected if selected else None
    if sel:
        insample = {n: r for n, r in ratios.items() if n in sel}
        missing = sorted(sel - set(ratios))
        if missing:
            print(f'  ... WARNING: {len(missing)} selected names absent from MassModels: '
                  f'{missing[:5]}')
        wn = max(insample, key=insample.get)
        t.check(f'V_bar < V_obs at R_max across the {len(insample)} SELECTED galaxies',
                insample[wn] < 1.0, f'worst is {wn} at {insample[wn]:.3f}')
    else:
        wn = max(ratios, key=ratios.get)
        t.check('V_bar < V_obs at R_max for at least 95% of the full 175',
                sum(r < 1.0 for r in ratios.values()) >= 0.95 * len(ratios),
                f'worst is {wn} at {ratios[wn]:.3f}; '
                f'no selected_galaxies.csv found, so the full sample was used')

    demo = [('NGC0024', 50, 150), ('NGC7814', 100, 350), ('NGC2841', 150, 400)]
    for nm, lo, hi in demo:
        if nm not in gals:
            t.skip(f'{nm} magnitude check', 'galaxy absent')
            continue
        g = gals[nm]
        th = dict(m22=1.0, log10_Msol0=8.6, log10_rn=1.0, alpha=ALPHA_FIDUCIAL, Yd=Yd, Yb=Yb)
        th['log10_rn'], th['alpha'] = close_halo(g, th, cmap)
        res = forward_model(g, th, cmap)
        vmax = res['V_model'].max()
        d = res['diag']
        t.check(f'{nm} V_model peak in [{lo}, {hi}] km/s',
                lo <= vmax <= hi, f'{vmax:.1f} km/s')
        print(f'      r_c0={d["rc0_kpc"]:.3f} kpc  f_b={d["fb_core"]:.4f}  '
              f'eta={d["eta"]:.3f}  f_r={d["f_r"]:.4f}  f_rho={d["f_rho"]:.4f}  '
              f'closure={d["mass_closure"]:.3f}  in_box={res["in_box"]}')

    # How often does the validity box bite over the whole sample?
    scan = {n: g for n, g in gals.items() if not selected or n in selected}
    n_ok = n_lowr = n_bad_eta = n_bad_fb = 0
    for nm, g in scan.items():
        th = dict(m22=1.0, log10_Msol0=8.6, log10_rn=1.0, alpha=ALPHA_FIDUCIAL, Yd=Yd, Yb=Yb)
        d = forward_model(g, th, cmap)['diag']
        n_ok += int(BOX_FB[0] <= d['fb_core'] <= BOX_FB[1]
                    and BOX_ETA[0] <= (d['eta'] if np.isfinite(d['eta']) else -1) <= BOX_ETA[1])
        n_lowr += int(d['rc0_below_Rmin'])
        n_bad_eta += int(not (np.isfinite(d['eta'])
                              and BOX_ETA[0] <= d['eta'] <= BOX_ETA[1]))
        n_bad_fb += int(not (BOX_FB[0] <= d['fb_core'] <= BOX_FB[1]))
    rc0_ref = rc0_from_Msol(10 ** 8.6, 1.0)
    n_2rc = sum(2 * rc0_ref < g.Rmin for g in scan.values())
    print(f'  ... box occupancy at m22=1, log10 M_sol0=8.6 (r_c0 = {rc0_ref:.3f} kpc), '
          f'over {len(scan)} galaxies:')
    print(f'        {n_ok} in box; {n_bad_eta} fail eta, {n_bad_fb} fail f_b')
    print(f'        {n_lowr} have r_c0 < R_min, and {n_2rc} have 2*r_c0 < R_min')
    print('      Those last two matter: with 2*r_c0 inside R_min the inner')
    print('      extrapolation forces M ~ R^3, the mass ratio is exactly 1/8, and')
    print('      eta is auto-rejected at the eta -> inf edge no matter what the')
    print('      baryons do.  If n_2rc is close to the eta failure count, the')
    print('      rejections are DECISION D2 talking, not the galaxies.')
    print('      This is the Gap C diagnostic.  If it fires constantly across the')
    print('      real prior volume, the box needs extending with new BVP solves,')
    print('      which is a finding rather than a nuisance.')

    from scipy.special import i0 as _i0, i1 as _i1, k0 as _k0, k1 as _k1

    def _freeman_g(x):
        """M_eff/M_true for a thin exponential disk at R = x R_d."""
        y = 0.5 * x
        num = 4 * np.pi * y ** 2 * (_i0(y) * _k0(y) - _i1(y) * _k1(y))
        den = 2 * np.pi * (1 - (1 + x) * np.exp(-x))
        return x * num / den

    print()
    print(f'  DISK MASS CHANGE at r_c0 = {rc0_ref:.3f} kpc (m22=1, log10 M_sol0=8.6):')
    print(f'    {"galaxy":<12}{"Rd":>7}{"rc0/Rd":>8}{"Mnew/Mold":>11}'
          f'{"gas%":>7}{"gas_resid%":>12}')
    shown = 0
    for nm, g in scan.items():
        if not np.isfinite(g.Rd) or g.Rd <= 0:
            continue
        new = float(g.M_bar_enclosed(rc0_ref, Yd, Yb)[0])
        old = float(g.M_bar_enclosed_old(rc0_ref, Yd, Yb)[0])
        if old <= 0 or new <= 0:
            continue
        x = rc0_ref / g.Rd
        m_gas = rc0_ref * float(g._g_at(rc0_ref, g.g_gas, g.s_gas)[0]) / G_KPC
        gas_pc = 100.0 * m_gas / new
        resid = gas_pc * (1.0 / _freeman_g(x) - 1.0) if x > 0 else np.nan
        print(f'    {nm:<12}{g.Rd:>7.2f}{x:>8.3f}{new/old:>11.3f}'
              f'{gas_pc:>7.1f}{resid:>12.1f}')
        shown += 1
        if shown >= 12:
            break
    print('    Expect Mnew/Mold roughly 1.1x to 2.5x here, NOT 2x to 4x.')
    print('    Near 1.0 across the board means the SB columns are not parsing.')
    print('    gas_resid% is INDICATIVE, not a bound: it applies the STELLAR')
    print('    scale length to the gas.  HI is more extended, so x_gas < x_star,')
    print('    g is smaller, and the TRUE gas residual is LARGER than shown.')
    print('    A real bound needs Sigma_gas, which SPARC tabulates in neither')
    print('    MassModels nor Rotmod.  MHI and RHI from the main table would do')
    print('    it; that is Change 3 work.')

    print()
    print(f'  {t.n - t.fail} / {t.n} passed, {t.fail} failed')
    return t.fail


# =====================================================================
# SECTION 9.  DEMO FIGURE
# =====================================================================

def demo(library_path, massmodels_path, outdir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    cmap = CorrectionMap(library_path)
    gals = read_massmodels(massmodels_path)
    names = [n for n in ('NGC0024', 'NGC7814', 'NGC2841') if n in gals]

    fig, axes = plt.subplots(1, len(names), figsize=(5.0 * len(names), 4.6))
    axes = np.atleast_1d(axes)

    m22_demo = 0.3     # low enough that a ~2 kpc core is reachable at sane M_sol,0
    for ax, nm in zip(axes, names):
        g = gals[nm]
        # Put the core just outside R_min so eta is MEASURED, not extrapolated,
        # then derive M_sol,0 from the constraint.  This is the well-posed
        # counterpart to the old fixed (m22, M_sol,0) point, at which NGC7814 and
        # NGC2841 fell inside R_min and their descriptors were fabricated.
        rc0_demo = max(1.3 * g.Rmin, 0.8)
        M_sol0_demo = K_M_RC / (m22_demo ** 2 * rc0_demo)
        th = dict(m22=m22_demo, log10_Msol0=np.log10(M_sol0_demo),
                  log10_rn=1.0, alpha=ALPHA_FIDUCIAL, Yd=0.5, Yb=0.7)
        th['log10_rn'], th['alpha'] = close_halo(g, th, cmap)
        Rf = np.geomspace(max(1e-2, 0.2 * g.Rmin), g.Rmax, 400)
        cor = forward_model(g, th, cmap, apply_correction=True, R=Rf)
        unc = forward_model(g, th, cmap, apply_correction=False, R=Rf)
        d = cor['diag']

        ax.errorbar(g.R, g.Vobs, yerr=g.e_Vobs, fmt='o', ms=4, color='k',
                    lw=1, capsize=2, label='SPARC $V_{\\rm obs}$', zorder=5)
        ax.plot(Rf, cor['V_bar'], color='#8c6d31', lw=1.6, ls='--', label='$V_{\\rm bar}$')
        ax.plot(Rf, cor['V_halo'], color='#7570b3', lw=1.6, ls=':', label='$V_{\\rm NFW}$')
        ax.plot(Rf, unc['V_sol'], color='#d95f02', lw=1.6, ls='-.',
                label='$V_{\\rm sol}$ uncorrected')
        ax.plot(Rf, cor['V_sol'], color='#d95f02', lw=2.2, label='$V_{\\rm sol}$ corrected')
        ax.plot(Rf, unc['V_model'], color='#1b9e77', lw=1.6, ls='-.',
                label='$V_{\\rm model}$ uncorrected')
        ax.plot(Rf, cor['V_model'], color='#1b9e77', lw=2.6, label='$V_{\\rm model}$ corrected')
        ax.axvline(d['rc0_kpc'], color='gray', lw=0.8, ls=':')
        ax.axvline(d['rc_kpc'], color='#d95f02', lw=0.8, ls=':')

        ax.set_xlabel('$R$  [kpc]')
        ax.set_ylabel('$V$  [km s$^{-1}$]')
        ax.set_title(nm)
        ax.set_xlim(0, g.Rmax * 1.03)
        ax.set_ylim(0, max(g.Vobs.max(), cor['V_model'].max()) * 1.25)
        ax.grid(alpha=0.25)
        txt = (f"$m_{{22}}$ = {th['m22']:.2g},  "
               f"$\\log_{{10}}M_{{\\rm sol,0}}$ = {th['log10_Msol0']:.2f}\n"
               f"$r_{{c0}}$ = {d['rc0_kpc']:.2f} kpc  "
               f"($R_{{\\rm min}}$ = {g.Rmin:.2f})\n"
               f"$f_{{b,\\rm core}}$ = {d['fb_core']:.3f}\n"
               f"$\\eta$ = {d['eta']:.2f}"
               f"  ({'measured' if not d['eta_extrapolated'] else 'EXTRAP'})\n"
               f"$f_r$ = {d['f_r']:.3f},  $f_\\rho$ = {d['f_rho']:.3f}\n"
               f"closure = {d['mass_closure']:.3f}\n"
               f"in box: {cor['in_box']}")
        ax.text(0.97, 0.03, txt, transform=ax.transAxes, ha='right', va='bottom',
                fontsize=8, bbox=dict(boxstyle='round', fc='white', alpha=0.85))
        ax.legend(fontsize=7, loc='upper left', framealpha=0.9)

        print(f'{nm}:  ' + '  '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}'
                                     for k, v in d.items()))

    fig.suptitle('Stage 4 forward model at a well-posed illustrative point '
                 '($m_{22}$ = 0.3, $r_{c0}$ = max(1.3 $R_{\\rm min}$, 0.8 kpc) so '
                 '$\\eta$ is measured; $\\Upsilon_d$ = 0.5, $\\Upsilon_b$ = 0.7, '
                 '$c_{200}$ = 10, $M_{200}$ closed at $R_{\\rm max}$).  Not a fit.',
                 fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = os.path.join(outdir, 'forward_model_demo.png')
    fig.savefig(out, dpi=180, bbox_inches='tight')
    print(f'\nwrote {out}')


# =====================================================================
# SECTION 9b.  SCAN: where in parameter space is the sample usable? (Stage 5 gate)
# =====================================================================
# The descriptors depend only on (m22, M_sol0, Yd, Yb).  M200 and c200 never
# enter, so the scan needs no halo and is cheap.  It answers the one question
# that blocks Stage 5: is there a region of (m22, M_sol0) where enough of
# the selected sample is simultaneously inside the map's validity box, and is
# eta there measured or assumed?

SCAN_COLUMNS = ('galaxy,m22,log10_Msol0,rc0_kpc,Rmin_kpc,Rmax_kpc,'
                'fb_core,eta,mass_ratio,f_r,f_rho,mass_closure,'
                'fb_in_box,eta_finite,eta_in_box,in_box,'
                'eta_extrapolated,eta_fully_extrapolated,eta_outer_extrapolated,'
                's_gas,s_disk,s_bul')


def scan(library_path, massmodels_path, selected_path, outdir,
         m22_vals, rc0_vals, Yd=0.5, Yb=0.7):
    """Occupancy over (m22, r_c0).  M_sol,0 is DERIVED, not gridded.

    The constraint m22^2 = K / (r_c0 M_sol,0) means a rectangular grid in
    (m22, log10 M_sol,0) cuts diagonally across the physics: at high m22 the
    in-box cells run off the low-M_sol,0 corner and look empty for a purely
    numerical reason.  Gridding r_c0 directly follows the constraint surface,
    so every cell is a genuine (core size, particle mass) pair and M_sol,0 is
    whatever those imply.  r_c0 is also the quantity the box actually cares
    about: eta needs r_c0 >= R_min, f_b needs r_c0 small enough that the core
    does not swallow the baryons.
    """
    cmap = CorrectionMap(library_path)
    gals = read_massmodels(massmodels_path)
    selected = read_selected(selected_path)
    if selected:
        gals = {n: g for n, g in gals.items() if n in selected}
        print(f'scanning the {len(gals)} SELECTED galaxies')
    else:
        print(f'no selection file; scanning all {len(gals)} galaxies')
    n = len(gals)

    rows = []
    valid = np.zeros((len(m22_vals), len(rc0_vals)), dtype=int)   # in box AND measured
    raw = np.zeros_like(valid)                                    # in box, any provenance
    only_fb = np.zeros_like(valid)     # eta measured & in box, fails ONLY on f_b
    outer = np.zeros_like(valid)      # valid, but outer match beyond R_max
    usable_for_some_rc = set()         # galaxies valid in at least one cell

    for i, m22 in enumerate(m22_vals):
        for a, rc0 in enumerate(rc0_vals):
            M_sol0 = K_M_RC / (m22 ** 2 * rc0)
            lM = np.log10(M_sol0)
            for nm, g in gals.items():
                fb, eta, ratio = map_descriptors(g, M_sol0, rc0, Yd, Yb)
                ex, fx, ox = descriptor_provenance(g, rc0)
                fb_ok = BOX_FB[0] <= fb <= BOX_FB[1]
                eta_fin = bool(np.isfinite(eta))
                eta_ok = eta_fin and BOX_ETA[0] <= eta <= BOX_ETA[1]
                measured = not ex
                is_raw = bool(fb_ok and eta_ok)
                is_valid = bool(is_raw and measured)
                if is_raw:
                    raw[i, a] += 1
                if is_valid:
                    valid[i, a] += 1
                    if ox:
                        outer[i, a] += 1
                    usable_for_some_rc.add(nm)
                    f_r, f_rho, _ = cmap(0.0, fb, eta)
                else:
                    f_r = f_rho = np.nan
                # measured, eta in box, but f_b too big: the return on extending
                # the map above f_b = 0.8 with new BVP solves (a Stage 6 question)
                if measured and eta_ok and not fb_ok:
                    only_fb[i, a] += 1
                rows.append(
                    f'{nm},{m22:.6g},{lM:.4f},{rc0:.6g},{g.Rmin:.4g},{g.Rmax:.4g},'
                    f'{fb:.6g},{eta:.6g},{ratio:.6g},{f_r:.6g},{f_rho:.6g},'
                    f'{f_rho * f_r ** 3 if np.isfinite(f_r) else np.nan:.6g},'
                    f'{int(fb_ok)},{int(eta_fin)},{int(eta_ok)},{int(is_valid)},'
                    f'{int(ex)},{int(fx)},{int(ox)},'
                    f'{g.s_gas:.4f},{g.s_disk:.4f},{g.s_bul:.4f}')

    out = os.path.join(outdir, f'forward_model_scan_{INNER_EXTRAP}.csv')
    with open(out, 'w') as fh:
        fh.write(SCAN_COLUMNS + '\n')
        fh.write('\n'.join(rows) + '\n')

    def table(M, title):
        print()
        print(title)
        print('  r_c0 kpc' + ''.join(f'{v:>7.3g}' for v in rc0_vals))
        print('  m22')
        for i, m22 in enumerate(m22_vals):
            print(f'  {m22:>6.3g}  ' + ''.join(f'{M[i, a]:>7d}' for a in range(len(rc0_vals))))

    table(valid, f'VALID out of {n}: in box AND eta measured (r_c0 >= R_min).')
    print('  With REQUIRE_MEASURED_ETA this is the count Stage 5 actually uses,')
    print('  and it is identical under powerlaw and solid_body by construction.')
    table(raw, f'RAW out of {n}: in box, eta either measured or extrapolated.')
    print('  raw - valid is the extrapolation-only inflation the old scan reported.')
    table(outer, f'OF THE VALID: how many have 2*r_c0 > R_max, i.e. the outer')
    print('  Plummer match is extrapolated.  NOT rejected.  This bias runs')
    print('  OPPOSITE to the disk-mass bias: it pushes eta too LOW (too much')
    print('  compression), while R V^2/G on the disk pushes eta too HIGH.')
    table(only_fb, f'BLOCKED BY f_b out of {n}: eta measured & in box, f_b > 0.8.')
    print('  This is the Stage 6 payoff: galaxies that would become usable if the')
    print('  map were extended above f_b = 0.8 with new BVP solves.')

    i, a = np.unravel_index(np.argmax(valid), valid.shape)
    print()
    print(f'BEST CELL (by valid count): m22 = {m22_vals[i]:.4g}, '
          f'r_c0 = {rc0_vals[a]:.4g} kpc, '
          f'log10 M_sol,0 = {np.log10(K_M_RC / (m22_vals[i] ** 2 * rc0_vals[a])):.3f}')
    print(f'  {valid[i, a]}/{n} valid, {raw[i, a]}/{n} raw, '
          f'{only_fb[i, a]} more blocked only by f_b')
    print()
    print(f'PER-GALAXY UNION: {len(usable_for_some_rc)}/{n} galaxies are valid for')
    print('  at least one r_c0 at some m22 on this grid.  Because M_sol,0 is')
    print('  per-galaxy in Stage 7, THIS union, not any single cell, is the real')
    print('  ceiling on how many galaxies Stage 7 can use.')
    print()
    print(f'wrote {out}   ({len(rows)} rows)')
    return out


# =====================================================================
# SECTION 10.  OPTIONAL BVP CALIBRATION  (opt-in, measures the Gap E seam)
# =====================================================================

def calibrate():
    """Solve the isolated BVP once and report X_C0, mu0 and the mass seam.

    This is the only thing in this file that runs a solve, and it only runs
    when you ask for it.  Takes a few seconds.
    """
    from scipy.integrate import solve_bvp
    try:
        from numpy import trapezoid as trapz      # numpy >= 2.0
    except ImportError:
        from numpy import trapz

    X_EPS, X_MAX, N = 1e-4, 40.0, 4000
    xg = np.linspace(X_EPS, X_MAX, N)

    a = 2.0 ** 0.25 - 1.0
    s = xg * (1 + a * xg ** 2) ** -4
    from scipy.integrate import cumulative_trapezoid
    M = np.zeros_like(xg)
    M[1:] = cumulative_trapezoid(s ** 2, xg)
    vp = M / xg ** 2
    vp[0] = 0.0
    v = -(trapz(vp, xg) - cumulative_trapezoid(vp, xg, initial=0.0))
    y0 = np.vstack([s, np.gradient(s, xg), v, vp])

    rhs = lambda x, y, p: np.array([y[1], 2 * (y[2] - p[0]) * y[0], y[3],
                                    y[0] ** 2 / x ** 2 - (2 / x) * y[3]])
    bc = lambda ya, yb, p: np.array([ya[0] - X_EPS, ya[1] - 1.0, ya[3], yb[0], yb[2]])

    sol = solve_bvp(rhs, bc, xg, y0, p=[-0.682], tol=1e-8, max_nodes=80000, verbose=0)
    if not sol.success:
        raise RuntimeError(sol.message)

    x, ss = sol.x, sol.y[0]
    rho = (ss / x) ** 2
    i = np.where(rho < 0.5 * rho[0])[0][0]
    xc0 = x[i - 1] + (0.5 * rho[0] - rho[i - 1]) / (rho[i] - rho[i - 1]) * (x[i] - x[i - 1])
    mu0 = trapz(ss ** 2, x)

    mu0_schive = SCHIVE_MASS_COEF * RHO_C_NORM / K_HBAR2_OVER_GM2 / X_C0

    print('=' * 74)
    print('  ISOLATED BVP CALIBRATION')
    print('=' * 74)
    print(f'  eps0            = {sol.p[0]:.12f}')
    print(f'  x_c0 measured   = {xc0:.9f}')
    print(f'  x_c0 hard-coded = {X_C0:.9f}      offset {100*(xc0/X_C0-1):+.4f}%')
    print(f'  mu0  measured   = {mu0:.9f}   (BVP mass integral)')
    print(f'  mu0  implied by the Schive shape = {mu0_schive:.9f}')
    print(f'  GAP E MASS SEAM = {100*(mu0/mu0_schive-1):+.3f}%')
    print()
    print('  Exact BVP relation:  M_sol0 * r_c0 = [hbar^2/(G m^2)] * mu0 * x_c0')
    print(f'                     = {K_HBAR2_OVER_GM2*mu0*xc0:.6e} / m22^2  Msun kpc')
    print(f'  This file uses      {K_M_RC:.6e} / m22^2  Msun kpc')
    print(f'  difference {100*(K_M_RC/(K_HBAR2_OVER_GM2*mu0*xc0)-1):+.3f}%.  Quote it as a limitation.')


# =====================================================================
# SECTION 11.  CLI
# =====================================================================

def _find(candidates):
    for c in candidates:
        p = os.path.expanduser(c)
        if os.path.exists(p):
            return p
    return os.path.expanduser(candidates[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--library', default=None)
    ap.add_argument('--massmodels', default=None)
    ap.add_argument('--selected', default=None)
    ap.add_argument('--outdir', default='.')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--demo', action='store_true')
    ap.add_argument('--calibrate', action='store_true')
    ap.add_argument('--scan', action='store_true')
    ap.add_argument('--m22-grid', default='0.05,0.1,0.2,0.5,1,2',
                    help='comma-separated m22 values')
    ap.add_argument('--rc0-grid', default='0.3,0.5,0.7,1.0,1.5,2.0,3.0,5.0',
                    help='comma-separated r_c0 values in kpc; M_sol,0 is derived')
    ap.add_argument('--inner-extrap', default=None,
                    choices=['powerlaw', 'solid_body', 'flat'],
                    help='override DECISION D2 for this run (Stage 9 axis)')
    args = ap.parse_args()

    if args.inner_extrap:
        global INNER_EXTRAP
        INNER_EXTRAP = args.inner_extrap

    lib = args.library or _find(['data.csv',
                                 'step6_continuation_library.csv',
                                 '~/solitonValidation/data.csv',
                                 '~/solitonValidation/step6_continuation_library.csv'])
    mm = args.massmodels or _find(['MassModels_Lelli2016c.mrt',
                                   '~/solitonValidation/MassModels_Lelli2016c.mrt',
                                   'data/MassModels_Lelli2016c.mrt'])
    sel = args.selected or _find(['selected_galaxies.csv',
                                  '~/solitonValidation/selected_galaxies.csv'])
    os.makedirs(args.outdir, exist_ok=True)

    if not (args.selftest or args.demo or args.calibrate or args.scan):
        ap.print_help()
        return 0

    rc = 0
    if args.calibrate:
        calibrate()
        print()
    if args.selftest:
        if not os.path.exists(lib):
            print(f'library not found: {lib}', file=sys.stderr)
            return 2
        rc = selftest(lib, mm, sel)
        print()
    if args.demo:
        if not os.path.exists(mm):
            print(f'MassModels file not found: {mm}', file=sys.stderr)
            return 2
        demo(lib, mm, args.outdir)
    if args.scan:
        if not os.path.exists(mm):
            print(f'MassModels file not found: {mm}', file=sys.stderr)
            return 2
        m22_vals = np.array([float(v) for v in args.m22_grid.split(',')])
        rc0_vals = np.array([float(v) for v in args.rc0_grid.split(',')])
        print(f'INNER_EXTRAP = {INNER_EXTRAP}, N_INNER_FIT = {N_INNER_FIT}, '
              f'PLUMMER_MATCH_FACTOR = {PLUMMER_MATCH_FACTOR}, '
              f'REQUIRE_MEASURED_ETA = {REQUIRE_MEASURED_ETA}')
        scan(lib, mm, sel, args.outdir, m22_vals, rc0_vals)
    return rc


if __name__ == '__main__':
    sys.exit(main())