"""
profile_fidelity_check.py
=========================================================================
Profile-fidelity check for the ULDM soliton correction map (f_r, f_rho).

Question
--------
My 630 datapoints library stores only the scalars (f_r, f_rho, eps); the full radial
profile s(x) is computed and discarded during the sweep. So to ask
"after applying f_r and f_rho, does the deformed soliton keep the isolated
Schive SHAPE, or does rescaling the isolated profile incur a shape error the
two scalars cannot capture?" I must RE-SOLVE the BVP and inspect the profile.

Method
------
1. Reproduce the SolitonModified.py solver config EXACTLY
   (linspace, X_EPS=1e-4, X_MAX=40, N=4000, tol=1e-8, half-density core,
    f_r = xc/xc0, f_rho = mu0/mu).
2. Re-solve representative grid points with continuation, and VALIDATE:
   my (f_r, f_rho) must match your stored library values. If they don't
   (dfr/dfrho not ~0), the solve landed on the wrong branch and the point
   is rejected -- this is the guard that keeps the profiles honest.
3. Two fidelity metrics per point:
   (A) shape_max  : deformed density vs isolated density, each in units of its
                    OWN core radius and OWN central density -> max|delta rho_hat|
                    over r <= 3 r_c. Pure shape residual (scale-free).
   (B) V_rms/V_max: reconstruct the soliton by rescaling the isolated profile in
                    radius (f_r) and amplitude (mass-matched to the deformed
                    total mass, C = 1/(f_r^3 f_rho)), then compare the implied
                    circular velocity V(r)=sqrt(M(<r)/r) to the exact deformed
                    V(r) over 0.1..5 r_c. This is the rotation-curve error.

Mass-matched reconstruction identity (used in metric B), derived from
rho_recon(x)=C*rho_iso(x/f_r) with C=1/(f_r^3 f_rho):
   M_recon(<x) = (1/f_rho) * M_iso(<x/f_r)
which reproduces the deformed total mass exactly, so the only residual is shape.

Caveat
------
The deepest-compression points (f_b=0.8 at eta>=2, both eta=5 points, strong
combined cases) are among the ~10 library points that need full path
continuation + a higher-resolution re-solve. The generic continuation here
rejects them (node check / branch flip); they are excluded, not trusted.
=========================================================================
"""

import numpy as np
import csv, warnings
from scipy.integrate import solve_bvp, cumulative_trapezoid
from scipy.interpolate import interp1d
from numpy import trapezoid as trapz
warnings.filterwarnings("ignore")

# ---- EDIT THIS: path to your library CSV ---------------------------------
LIB_CSV   = "step6_continuation_library.csv"
OUT_CSV   = "fidelity_results.csv"
OUT_PNG   = "profile_fidelity.png"
MAKE_PLOT = True
# --------------------------------------------------------------------------

# ==== solver config: MATCH SolitonModified.py / the library exactly ========
X_EPS, X_MAX, N = 1e-4, 40.0, 4000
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

# ==== isolated baseline ====================================================
sol_iso = solve_bvp(
    lambda xg, yg, p: [yg[1], 2*(yg[2]-p[0])*yg[0], yg[3], yg[0]**2/xg**2 - (2/xg)*yg[3]],
    _bc, x_grid, build_guess(x_grid), p=[-0.682], tol=1e-8, max_nodes=80000)
assert sol_iso.success, "isolated solve failed"
x0, s0, eps0 = sol_iso.x, sol_iso.y[0], sol_iso.p[0]
xc0 = core_radius(x0, s0)
mu0 = trapz(s0**2, x0)
print(f"isolated: eps0={eps0:.7f}  xc0={xc0:.6f}  mu0={mu0:.6f}")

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
M_iso         = cumulative_trapezoid(s0**2, x0, initial=0.0)   # enclosed mass ~ int s^2 dx
Miso_of_x     = interp1d(x0, M_iso, bounds_error=False, fill_value=(0.0, M_iso[-1]))

# ==== external potential + single solve ====================================
def v_ext(x, Xi, fb, eta):
    out = np.zeros_like(x)
    if Xi: out += -Xi / x
    if fb: out += -fb * (1 + eta**2)**1.5 / np.sqrt(x**2 + (eta*xc0)**2)
    return out

def solve_one(Xi, fb, eta, yw, node_check=True):
    def rhs(xg, yg, p):
        return np.array([yg[1],
                         2*(yg[2] + v_ext(xg, Xi, fb, eta) - p[0])*yg[0],
                         yg[3],
                         yg[0]**2/xg**2 - (2/xg)*yg[3]])
    sol = solve_bvp(rhs, _bc, x_grid.copy(), yw.copy(), p=[eps0], tol=1e-8, max_nodes=80000)
    if not sol.success:
        return None
    if node_check and np.min(sol.y[0]) < -1e-3:   # reject excited (non-ground) branch
        return None
    yf = np.zeros((4, N))
    for i in range(4):
        yf[i] = interp1d(sol.x, sol.y[i], bounds_error=False,
                         fill_value=(sol.y[i][0], 0.0))(x_grid)
    yf[0] = np.clip(yf[0], 0, None)
    return sol, yf

# library grid values, used as continuation stepping stones
FB = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.8]
XI = [0.0, 0.01, 0.03, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]

def solve_simple(Xi_t, fb_t, eta):
    """Ramp fb 0->fb_t (Xi=0) along grid values, then Xi 0->Xi_t. Fast; good for
       compact/moderate baryons, SMBH, and combined points at eta<=1."""
    y = y_iso_f.copy(); sol = None
    for fb in [f for f in FB if f <= fb_t + 1e-9]:
        r = solve_one(0.0, fb, eta, y, node_check=False)
        if r is None: return None
        sol, y = r
    for Xi in [xi for xi in XI if 0 < xi <= Xi_t + 1e-9]:
        r = solve_one(Xi, fb_t, eta, y, node_check=False)
        if r is None: return None
        sol, y = r
    return sol

def solve_diffuse(fb_t, eta_t, nfb=20, neta=20):
    """Two-stage node-checked continuation for diffuse baryons (Xi=0):
       (1) ramp fb 0->fb_t at eta_ref=0.3 (compact, robust),
       (2) ramp eta 0.3->eta_t at fb_t (grows total baryon mass smoothly).
       Robust up to ~ (fb=0.5, eta=2). Deepest points still flip branch."""
    y = y_iso_f.copy(); sol = None; eta_ref = 0.3
    for fb in np.linspace(0, fb_t, nfb)[1:]:
        r = solve_one(0.0, fb, eta_ref, y)
        if r is None: return None
        sol, y = r
    for eta in np.linspace(eta_ref, eta_t, neta)[1:]:
        r = solve_one(0.0, fb_t, eta, y)
        if r is None: return None
        sol, y = r
    return sol

def solve_point(Xi, fb, eta):
    if fb > 0 and eta >= 1.5 and Xi == 0:
        return solve_diffuse(fb, eta)
    return solve_simple(Xi, fb, eta)

# ==== fidelity metrics =====================================================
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
    M_rec = (1.0/frho) * Miso_of_x(x/fr)          # = C f_r^3 M_iso(x/f_r), C=1/(f_r^3 f_rho)
    V_rec = np.sqrt(np.clip(M_rec, 0, None) / x)
    reg = (x >= 0.1*xc) & (x <= 5.0*xc) & (V_def > 1e-6)
    dV = (V_rec[reg] - V_def[reg]) / V_def[reg]
    Vrms = np.sqrt(np.mean(dV**2)) * 100
    Vmax = np.nanmax(np.abs(dV)) * 100
    return fr, frho, shape, Vrms, Vmax, (x, xc, rho, V_def, V_rec)

# ==== library for validation ===============================================
lib = {}
for row in csv.DictReader(open(LIB_CSV)):
    lib[(round(float(row['Xi']),4), round(float(row['fb_core']),4), round(float(row['eta']),4))] = (
        float(row['f_r']), float(row['f_rho']))

# representative points spanning the deformation space (all exist in the grid)
groups = {
    'SMBH'        : [(0.1,0,1),(0.2,0,1),(0.35,0,1),(0.5,0,1),(0.75,0,1),(1.0,0,1)],
    'bary_compact': [(0,0.1,0.3),(0,0.3,0.3),(0,0.5,0.3),(0,0.8,0.3)],
    'bary_mid'    : [(0,0.3,1.0),(0,0.5,1.0),(0,0.8,1.0)],
    'bary_diffuse': [(0,0.3,2.0),(0,0.5,2.0)],
    'combined'    : [(0.2,0.3,0.5),(0.35,0.5,1.0),(0.5,0.5,1.0)],
}

VALID_TOL = 0.05   # percent; reject if my f_r/f_rho miss the library by more than this
print(f"\n{'group':<13}{'Xi':>5}{'fb':>5}{'eta':>5}{'f_r':>8}{'f_rho':>8}"
      f"{'dfr%':>8}{'dfrho%':>8}{'shape%':>8}{'Vrms%':>7}{'Vmax%':>7}")
print("-"*96)

rows, store = [], {}
for grp, pts in groups.items():
    for p in pts:
        Xi, fb, eta = p
        sol = solve_point(*p)
        if sol is None:
            print(f"{grp:<13}{Xi:>5}{fb:>5}{eta:>5}   solve failed (excluded)")
            continue
        fr, frho, sh, vr, vm, prof = metrics(sol)
        lfr, lfrho = lib.get((round(Xi,4),round(fb,4),round(eta,4)), (np.nan, np.nan))
        dfr   = 100*(fr-lfr)/lfr     if lfr==lfr   else np.nan
        dfrho = 100*(frho-lfrho)/lfrho if lfrho==lfrho else np.nan
        # validation guard: reject points that don't reproduce the library
        if not (abs(dfr) < VALID_TOL and abs(dfrho) < VALID_TOL):
            print(f"{grp:<13}{Xi:>5}{fb:>5}{eta:>5}{fr:>8.3f}{frho:>8.3f}"
                  f"{dfr:>8.3f}{dfrho:>8.3f}   REJECTED (branch flip / stiff)")
            continue
        rows.append((grp, Xi, fb, eta, fr, frho, sh, vr, vm))
        store[p] = prof
        print(f"{grp:<13}{Xi:>5}{fb:>5}{eta:>5}{fr:>8.3f}{frho:>8.3f}"
              f"{dfr:>8.3f}{dfrho:>8.3f}{sh:>8.2f}{vr:>7.2f}{vm:>7.2f}")

# ==== write CSV ============================================================
with open(OUT_CSV, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['group','Xi','fb','eta','f_r','f_rho','shape_maxpct','V_rms_pct','V_max_pct'])
    for r in rows:
        w.writerow([r[0], r[1], r[2], r[3], f'{r[4]:.4f}', f'{r[5]:.4f}',
                    f'{r[6]:.2f}', f'{r[7]:.2f}', f'{r[8]:.2f}'])
print(f"\nwrote {OUT_CSV}  ({len(rows)} validated points)")

# ==== figure ===============================================================
if MAKE_PLOT:
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    col = {'SMBH':'#c0392b','bary_compact':'#e67e22','bary_mid':'#27ae60',
           'bary_diffuse':'#2980b9','combined':'#8e44ad'}
    lab = {'SMBH':'SMBH (Ξ), η=1','bary_compact':'baryon compact η=0.3',
           'bary_mid':'baryon η=1','bary_diffuse':'baryon diffuse η=2','combined':'combined'}
    for grp in col:
        d = [r for r in rows if r[0]==grp]
        if not d: continue
        ax[0].plot([1-r[4] for r in d], [r[7] for r in d], 'o-', color=col[grp], label=lab[grp], ms=6)
    ax[0].set_xlabel('core compression  1 − f_r'); ax[0].set_ylabel('rotation-curve error  V_rms (%)')
    ax[0].set_title('Shape-approx. error vs deformation'); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)

    if (0,0.8,1.0) in store:
        x, xc, rho, Vd, Vr = store[(0,0.8,1.0)]
        ax[1].plot(x/xc, rho/rho[0], 'k', lw=2, label='deformed (exact)')
        ax[1].plot(xi_iso, rho_iso_hat, '--', color='#27ae60', lw=2, label='isolated Schive (rescaled by f_r)')
        ax[1].set_xlim(0,4); ax[1].set_xlabel('r / r_c'); ax[1].set_ylabel('ρ / ρ(0)')
        ax[1].set_title('Baryon Ξ=0, f_b=0.8, η=1  (f_r=0.74)\nshape preserved'); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)

    if (0.75,0,1) in store:
        x, xc, rho, Vd, Vr = store[(0.75,0,1)]
        ax[2].plot(x/xc, rho/rho[0], 'k', lw=2, label='deformed (exact)')
        ax[2].plot(xi_iso, rho_iso_hat, '--', color='#c0392b', lw=2, label='isolated Schive (rescaled by f_r)')
        ax[2].set_xlim(0,4); ax[2].set_xlabel('r / r_c'); ax[2].set_ylabel('ρ / ρ(0)')
        ax[2].set_title('Strong SMBH Ξ=0.75\nshape breaks'); ax[2].legend(fontsize=8); ax[2].grid(alpha=.3)

    plt.tight_layout(); plt.savefig(OUT_PNG, dpi=130, bbox_inches='tight')
    print(f"wrote {OUT_PNG}")
