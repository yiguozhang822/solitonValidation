"""
deep_point_resolve.py
=========================================================================
Stage 6, Blocker 1: purpose-built re-solve of the four deepest-compression
points that profile_fidelity_check.py excludes by design.

Target points (all are valid=1, nodes=0 in step6_continuation_library.csv,
so the library values are trustworthy and serve as a hard validation target):

    (Xi=0.0, fb=0.8, eta=2.0)    library f_r=0.751410  f_rho=2.562201
    (Xi=0.0, fb=0.5, eta=5.0)    library f_r=0.807212  f_rho=2.153913
    (Xi=0.0, fb=0.8, eta=5.0)    library f_r=0.748865  f_rho=2.749850
    (Xi=0.5, fb=0.8, eta=1.5)    library f_r=0.420382  f_rho=6.223056

WHY THE GENERIC CONTINUATION FAILS
----------------------------------
profile_fidelity_check.solve_one() passes p=[eps0] to solve_bvp on EVERY
continuation step. It carries the warm-start profile forward but resets the
eigenvalue guess to the isolated value -0.682 each time. For shallow
deformations eps stays near eps0 and this is harmless. For the deep points
it is not: the central depth of the external potential is

    v_ext(0) = -fb * (1+eta^2)^1.5 / (eta * xc0)

which at (fb=0.8, eta=5) is about -16.3, so the true eps is near -17. Handing
solve_bvp a profile consistent with eps ~ -17 alongside a parameter guess of
-0.682 is an inconsistent initial state, and the solver can relax onto an
excited branch. The node check then (correctly) rejects the point.

WHAT THIS SCRIPT DOES DIFFERENTLY
---------------------------------
1. EPS CARRY (the main fix). Each continuation step seeds solve_bvp with the
   previous step's converged eigenvalue, not eps0.
2. ADAPTIVE PATH. Legs are walked with recursive bisection: if a substep
   fails or trips the node check, that substep is split in half and retried,
   up to MAX_DEPTH levels. Effective resolution is n_sub * 2^MAX_DEPTH.
3. LOG-SPACED ETA RAMP. eta spans 0.3 -> 5.0; interpolating linearly
   oversamples the stiff small-eta end and undersamples the large-eta end.
4. ROBUST NODE DETECTION. min(s) < -1e-3 is an absolute threshold and does
   not scale with the amplitude of s, which changes by orders of magnitude in
   a deep well. Here the test is normalized: min(s)/max(s) < -NODE_REL, plus
   an explicit sign-change count restricted to the region where |s| is
   significant.
5. OPTIONAL DENSER MESH via GRID_N, off by default (see note below).

GRID NOTE
---------
GRID_N defaults to 4000, identical to the library and to
profile_fidelity_check.py, so the library-agreement test is apples-to-apples.
solve_bvp adaptively refines to tol=1e-8 regardless, so the initial mesh
mainly affects the convergence path, not the converged answer. Raising GRID_N
also perturbs xc0 and mu0 slightly, which shifts f_r and f_rho relative to the
stored library. Only raise it if a point refuses to converge at 4000, and
report the xc0/mu0 shift when you do.

Everything else (solver config, half-density core radius, f_r = xc/xc0,
f_rho = mu0/mu, and both fidelity metrics) is copied verbatim from
profile_fidelity_check.py so the numbers are directly comparable and can be
concatenated with fidelity_results.csv.

OUTPUT
------
    deep_point_resolve_results.csv   same 9 columns as fidelity_results.csv
    deep_point_resolve.png           profile overlays for the rescued points
=========================================================================
"""

import numpy as np
import csv, warnings, time
from scipy.integrate import solve_bvp, cumulative_trapezoid
from scipy.interpolate import interp1d
from numpy import trapezoid as trapz
warnings.filterwarnings("ignore")

# ---- paths ---------------------------------------------------------------
LIB_CSV   = "step6_continuation_library.csv"
OUT_CSV   = "deep_point_resolve_results.csv"
OUT_PNG   = "deep_point_resolve.png"
MAKE_PLOT = True

# ---- continuation controls ----------------------------------------------
GRID_N     = 4000      # keep at 4000 to match the library; see GRID NOTE
MAX_DEPTH  = 6         # bisection depth; 2^6 = 64x refinement of any substep
NODE_REL   = 1e-4      # reject if min(s)/max(s) < -NODE_REL
VALID_TOL  = 0.05      # percent; must reproduce library f_r/f_rho this closely
VERBOSE    = True

# ==== solver config: MATCH profile_fidelity_check.py / the library ========
X_EPS, X_MAX, N = 1e-4, 40.0, GRID_N
x_grid = np.linspace(X_EPS, X_MAX, N)


def build_guess(xg):
    a = 2.0**0.25 - 1.0
    s = xg * (1 + a * xg**2)**(-4)
    M = np.zeros_like(xg); M[1:] = cumulative_trapezoid(s**2, xg)
    vp = M / xg**2; vp[0] = 0.0
    v  = -(trapz(vp, xg) - cumulative_trapezoid(vp, xg, initial=0.0))
    y0 = np.zeros((4, xg.size))
    y0[0] = s; y0[1] = np.gradient(s, xg); y0[2] = v; y0[3] = vp
    return y0


def _bc(ya, yb, p):
    return np.array([ya[0]-X_EPS, ya[1]-1.0, ya[3], yb[0], yb[2]])


def core_radius(x, s):
    """Half-density crossing of rho=(s/x)^2: rho(x_c) = 0.5 rho(0)."""
    rho = (s / x)**2
    half = 0.5 * rho[0]
    idx = np.where(rho < half)[0]
    if len(idx) == 0 or idx[0] == 0:
        return np.nan
    i = idx[0]
    return x[i-1] + (half - rho[i-1]) / (rho[i] - rho[i-1]) * (x[i] - x[i-1])


def count_nodes(s, rel=NODE_REL):
    """Sign changes of s restricted to where |s| is significant.

    Amplitude-normalized so it behaves the same in a shallow well and in a
    deep one, unlike an absolute threshold on min(s).
    """
    smax = np.max(np.abs(s))
    if smax <= 0:
        return 999
    sig = s[np.abs(s) > rel * smax]
    if sig.size < 2:
        return 999
    return int(np.sum(np.diff(np.sign(sig)) != 0))


def is_ground_state(s):
    smax = np.max(np.abs(s))
    if smax <= 0:
        return False
    if np.min(s) / smax < -NODE_REL:
        return False
    return count_nodes(s) == 0


# ==== isolated baseline ===================================================
t0 = time.time()
sol_iso = solve_bvp(
    lambda xg, yg, p: [yg[1], 2*(yg[2]-p[0])*yg[0], yg[3], yg[0]**2/xg**2 - (2/xg)*yg[3]],
    _bc, x_grid, build_guess(x_grid), p=[-0.682], tol=1e-8, max_nodes=80000)
assert sol_iso.success, "isolated solve failed"
x0, s0, eps0 = sol_iso.x, sol_iso.y[0], sol_iso.p[0]
xc0 = core_radius(x0, s0)
mu0 = trapz(s0**2, x0)
print(f"isolated (GRID_N={GRID_N}): eps0={eps0:.7f}  xc0={xc0:.6f}  mu0={mu0:.6f}")
print("  reference (library grid, N=4000): xc0=1.299271  mu0=2.062237")

# fixed-grid isolated solution (warm-start seed)
y_iso_f = np.zeros((4, N))
for i in range(4):
    y_iso_f[i] = interp1d(x0, sol_iso.y[i], bounds_error=False,
                          fill_value=(sol_iso.y[i][0], 0.0))(x_grid)
y_iso_f[0] = np.clip(y_iso_f[0], 0, None)

# isolated shape references (core-radius units)
xi_iso        = x0 / xc0
rho_iso_hat   = (s0/x0)**2 / ((s0/x0)**2)[0]
iso_rho_of_xi = interp1d(xi_iso, rho_iso_hat, bounds_error=False, fill_value=0.0)
M_iso         = cumulative_trapezoid(s0**2, x0, initial=0.0)
Miso_of_x     = interp1d(x0, M_iso, bounds_error=False, fill_value=(0.0, M_iso[-1]))


# ==== external potential + single solve ===================================
def v_ext(x, Xi, fb, eta):
    out = np.zeros_like(x)
    if Xi: out += -Xi / x
    if fb: out += -fb * (1 + eta**2)**1.5 / np.sqrt(x**2 + (eta*xc0)**2)
    return out


def solve_one(Xi, fb, eta, yw, eps_guess, node_check=True):
    """Single BVP solve. eps_guess is CARRIED from the previous step; this is
    the difference from profile_fidelity_check.solve_one, which always
    passes eps0."""
    def rhs(xg, yg, p):
        return np.array([yg[1],
                         2*(yg[2] + v_ext(xg, Xi, fb, eta) - p[0])*yg[0],
                         yg[3],
                         yg[0]**2/xg**2 - (2/xg)*yg[3]])
    sol = solve_bvp(rhs, _bc, x_grid.copy(), yw.copy(), p=[eps_guess],
                    tol=1e-8, max_nodes=80000)
    if not sol.success:
        return None
    if node_check and not is_ground_state(sol.y[0]):
        return None
    yf = np.zeros((4, N))
    for i in range(4):
        yf[i] = interp1d(sol.x, sol.y[i], bounds_error=False,
                         fill_value=(sol.y[i][0], 0.0))(x_grid)
    yf[0] = np.clip(yf[0], 0, None)
    return sol, yf, float(sol.p[0])


# ==== adaptive continuation ===============================================
def lerp_point(a, b, t):
    """Interpolate between waypoints a=(Xi,fb,eta) and b=(Xi,fb,eta).

    Xi and fb linearly; eta in log space, because eta spans 0.3 -> 5.0 and a
    linear ramp would oversample the stiff small-eta end while taking large
    jumps at the diffuse end where the (1+eta^2)^1.5 prefactor grows fastest.
    """
    Xi  = a[0] + t * (b[0] - a[0])
    fb  = a[1] + t * (b[1] - a[1])
    eta = float(np.exp(np.log(a[2]) + t * (np.log(b[2]) - np.log(a[2]))))
    return Xi, fb, eta


def walk_leg(a, b, y, eps, n_sub, depth_budget, tag=""):
    """Walk from waypoint a to waypoint b in n_sub substeps, bisecting any
    substep that fails. Returns (sol, y, eps) or None."""
    sol = None
    t_prev = 0.0
    for k in range(1, n_sub + 1):
        t = k / n_sub
        res = _advance(a, b, t_prev, t, y, eps, depth_budget, tag)
        if res is None:
            return None
        sol, y, eps = res
        t_prev = t
    return sol, y, eps


def _advance(a, b, t_from, t_to, y, eps, depth, tag):
    """Try to step from t_from to t_to; on failure bisect and recurse."""
    Xi, fb, eta = lerp_point(a, b, t_to)
    res = solve_one(Xi, fb, eta, y, eps, node_check=True)
    if res is not None:
        sol, y_new, eps_new = res
        return sol, y_new, eps_new
    if depth <= 0:
        if VERBOSE:
            print(f"      {tag} FAILED at t={t_to:.4f} "
                  f"(Xi={Xi:.3f} fb={fb:.3f} eta={eta:.3f}), depth exhausted")
        return None
    t_mid = 0.5 * (t_from + t_to)
    if VERBOSE:
        print(f"      {tag} bisecting [{t_from:.4f},{t_to:.4f}] "
              f"-> midpoint t={t_mid:.4f}  (depth left {depth-1})")
    first = _advance(a, b, t_from, t_mid, y, eps, depth - 1, tag)
    if first is None:
        return None
    _, y, eps = first
    return _advance(a, b, t_mid, t_to, y, eps, depth - 1, tag)


def solve_via_path(waypoints, subs):
    """Walk a multi-leg path. waypoints is a list of (Xi,fb,eta); subs is a
    list of substep counts, one per leg."""
    assert len(subs) == len(waypoints) - 1
    y, eps, sol = y_iso_f.copy(), eps0, None
    for i in range(len(subs)):
        a, b = waypoints[i], waypoints[i+1]
        tag = f"leg{i+1} {a}->{b}"
        if VERBOSE:
            print(f"    {tag}  ({subs[i]} substeps)")
        res = walk_leg(a, b, y, eps, subs[i], MAX_DEPTH, tag)
        if res is None:
            return None
        sol, y, eps = res
        if VERBOSE:
            print(f"      leg{i+1} done, eps={eps:.6f}")
    return sol


# ==== fidelity metrics (verbatim from profile_fidelity_check.py) ==========
def metrics(sol):
    x, s = sol.x, sol.y[0]
    xc = core_radius(x, s); mu = trapz(s**2, x)
    fr, frho = xc/xc0, mu0/mu
    rho = (s / x)**2

    # (A) pure shape residual, in core-radius units, normalized to center
    xis = np.linspace(0.05, 3.0, 300)
    def_interp = interp1d(x/xc, rho/rho[0], bounds_error=False, fill_value=0.0)
    shape = np.nanmax(np.abs(def_interp(xis) - iso_rho_of_xi(xis))) * 100

    # (B) rotation-curve residual, mass-matched Schive reconstruction
    M_def = cumulative_trapezoid(s**2, x, initial=0.0)
    V_def = np.sqrt(np.clip(M_def, 0, None) / x)
    M_rec = (1.0/frho) * Miso_of_x(x/fr)
    V_rec = np.sqrt(np.clip(M_rec, 0, None) / x)
    reg = (x >= 0.1*xc) & (x <= 5.0*xc) & (V_def > 1e-6)
    dV = (V_rec[reg] - V_def[reg]) / V_def[reg]
    Vrms = np.sqrt(np.mean(dV**2)) * 100
    Vmax = np.nanmax(np.abs(dV)) * 100
    return fr, frho, shape, Vrms, Vmax, (x, xc, rho, V_def, V_rec)


# ==== library for validation ==============================================
lib = {}
for row in csv.DictReader(open(LIB_CSV)):
    lib[(round(float(row['Xi']),4), round(float(row['fb_core']),4), round(float(row['eta']),4))] = (
        float(row['f_r']), float(row['f_rho']))


# ==== the four excluded points, each with a hand-built path ===============
# ISO is the isolated start. eta is irrelevant when fb=0, so the start uses
# eta=0.3 purely so the first leg holds eta fixed while fb ramps up.
ISO = (0.0, 0.0, 0.3)

TARGETS = [
    # (group, target point, waypoints, substeps per leg)
    ('bary_diffuse', (0.0, 0.8, 2.0),
     [ISO, (0.0, 0.8, 0.3), (0.0, 0.8, 2.0)], [30, 40]),

    ('bary_eta5',    (0.0, 0.5, 5.0),
     [ISO, (0.0, 0.5, 0.3), (0.0, 0.5, 5.0)], [25, 50]),

    ('bary_eta5',    (0.0, 0.8, 5.0),
     [ISO, (0.0, 0.8, 0.3), (0.0, 0.8, 5.0)], [30, 60]),

    # combined: ramp fb at compact eta, then open eta, then switch on the SMBH
    # last. The 1/x cusp is the stiffest ingredient, so it goes on top of an
    # already-converged deformed profile rather than being ramped alongside.
    ('combined',     (0.5, 0.8, 1.5),
     [ISO, (0.0, 0.8, 0.3), (0.0, 0.8, 1.5), (0.5, 0.8, 1.5)], [30, 40, 40]),
]

print(f"\n{'group':<14}{'Xi':>5}{'fb':>5}{'eta':>6}{'f_r':>9}{'f_rho':>9}"
      f"{'dfr%':>9}{'dfrho%':>9}{'shape%':>8}{'Vrms%':>7}{'Vmax%':>7}")
print("-" * 100)

rows, store, failures = [], {}, []

for grp, pt, waypoints, subs in TARGETS:
    Xi, fb, eta = pt
    if VERBOSE:
        print(f"\n  === target {pt} ===")
    sol = solve_via_path(waypoints, subs)
    if sol is None:
        failures.append((grp, pt, "continuation failed"))
        print(f"{grp:<14}{Xi:>5}{fb:>5}{eta:>6}   CONTINUATION FAILED")
        continue

    fr, frho, sh, vr, vm, prof = metrics(sol)
    lfr, lfrho = lib.get((round(Xi,4), round(fb,4), round(eta,4)), (np.nan, np.nan))
    dfr   = 100*(fr-lfr)/lfr       if lfr == lfr     else np.nan
    dfrho = 100*(frho-lfrho)/lfrho if lfrho == lfrho else np.nan

    ok = (abs(dfr) < VALID_TOL) and (abs(dfrho) < VALID_TOL)
    if not ok:
        failures.append((grp, pt, f"library mismatch dfr={dfr:.3f}% dfrho={dfrho:.3f}%"))
        print(f"{grp:<14}{Xi:>5}{fb:>5}{eta:>6}{fr:>9.4f}{frho:>9.4f}"
              f"{dfr:>9.3f}{dfrho:>9.3f}   REJECTED (library mismatch)")
        continue

    rows.append((grp, Xi, fb, eta, fr, frho, sh, vr, vm))
    store[pt] = prof
    print(f"{grp:<14}{Xi:>5}{fb:>5}{eta:>6}{fr:>9.4f}{frho:>9.4f}"
          f"{dfr:>9.3f}{dfrho:>9.3f}{sh:>8.2f}{vr:>7.2f}{vm:>7.2f}")


# ==== write CSV ===========================================================
with open(OUT_CSV, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['group','Xi','fb','eta','f_r','f_rho','shape_maxpct','V_rms_pct','V_max_pct'])
    for r in rows:
        w.writerow([r[0], r[1], r[2], r[3], f'{r[4]:.4f}', f'{r[5]:.4f}',
                    f'{r[6]:.2f}', f'{r[7]:.2f}', f'{r[8]:.2f}'])

print(f"\nwrote {OUT_CSV}  ({len(rows)}/{len(TARGETS)} points recovered)")
if failures:
    print("\nSTILL OPEN:")
    for grp, pt, why in failures:
        print(f"  {grp} {pt}: {why}")
else:
    print("\nAll four deepest-compression points recovered and validated "
          "against the library. Blocker 1 clear.")
print(f"elapsed {time.time()-t0:.1f}s")


# ==== figure ==============================================================
if MAKE_PLOT and rows:
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    n = len(store)
    fig, ax = plt.subplots(1, n, figsize=(5.0*n, 4.6), squeeze=False)
    ax = ax[0]
    for j, (pt, prof) in enumerate(store.items()):
        x, xc, rho, Vd, Vr = prof
        fr = [r[4] for r in rows if (r[1], r[2], r[3]) == pt][0]
        ax[j].plot(x/xc, rho/rho[0], 'k', lw=2, label='deformed (exact)')
        ax[j].plot(xi_iso, rho_iso_hat, '--', color='#2980b9', lw=2,
                   label='isolated Schive (rescaled by $f_r$)')
        ax[j].set_xlim(0, 4)
        ax[j].set_xlabel('$r / r_c$'); ax[j].set_ylabel(r'$\rho / \rho(0)$')
        ax[j].set_title(f'Ξ={pt[0]}, $f_b$={pt[1]}, η={pt[2]}\n$f_r$={fr:.3f}')
        ax[j].legend(fontsize=8); ax[j].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(OUT_PNG, dpi=130, bbox_inches='tight')
    print(f"wrote {OUT_PNG}")
