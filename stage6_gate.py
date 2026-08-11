"""
stage6_gate.py
=========================================================================
STAGE 6: map-accuracy and resolution gate.

This is the gate Stage 7 has to pass through. It answers one question:
is the correction map accurate enough, over the region the SPARC sample
actually occupies, that a population MCMC will measure a real correction
effect rather than the map's own error?

Both Stage 6 blockers are already resolved:

  Blocker 1  the four deepest-compression points were recovered by
             deep_point_resolve.py; all four reproduce the library exactly.
             This script re-checks the merged fidelity table.

  Blocker 2  the "eigenvalue/grid-resolution discrepancy" was a
             MISDIAGNOSIS. The quantities that enter the unit bridge
             (x_c0, mu_0) agree across grids to better than 0.001%. The
             apparent 7.1% spread in eps_0 is an exact GAUGE artifact of
             the boundary condition v(X_MAX) = 0:

                 eps(X_MAX) = eps_inf + mu_0 / X_MAX

             eps carries no physical content here, and it does not enter
             forward_model.py's likelihood at all (it appears only as a
             printed diagnostic at line 1750). Test B below verifies the
             gauge law rather than treating it as an error.

WHAT THE GATE MEASURES
----------------------
  A  ANCHORS      re-solve the isolated soliton on both grids; confirm
                  x_c0, mu_0 and the bridge mu_0*x_c0 agree, and match the
                  hardcoded CALIB_XC0 / CALIB_MU0 in forward_model.py.
  B  GAUGE        confirm eps(X_MAX) = eps_inf + mu_0/X_MAX across grids.
                  Replaces the phantom "resolution discrepancy" term.
  C  MAP FIT      Chebyshev residuals, in-sample (data.csv, 630 pts) and
                  out-of-sample (out_of_sample_library.csv, 150 pts).
                  This is the map's OWN interpolation error and it is the
                  single largest controllable term in the budget.
  D  FIDELITY     merged profile-fidelity table, restricted to the region
                  the sample occupies.
  E  OPERATING    where the 66 spirals actually sit in (Xi, fb, eta), and
     REGION       how many survive the fb <= 0.8 domain wall.
  F  V-SENSITIVITY  finite-difference dV/V per unit df_r/f_r and
                  df_rho/f_rho, measured by running forward_model.py
                  itself with a perturbed map. No hand derivation: the
                  code is used as its own truth.
  G  BUDGET       combine C, D, F into a velocity-level error budget and
                  compare against the size of the correction effect.

OUTPUT
------
    stage6_budget.csv        machine-readable error budget
    stage6_map_residuals.csv per-point map residuals (out-of-sample)
    stage6_gate.png          residual + operating-region figure
    console PASS/FAIL verdict

Run from the directory holding forward_model.py, data.csv,
out_of_sample_library.csv, fidelity_results.csv,
deep_point_resolve_results.csv, forward_model_scan_powerlaw.csv,
MassModels_Lelli2016c.mrt, selected_galaxies.csv.
=========================================================================
"""

import numpy as np, pandas as pd, csv, os, sys, warnings, time
from scipy.integrate import solve_bvp, cumulative_trapezoid
from numpy import trapezoid as trapz
warnings.filterwarnings("ignore")

t_start = time.time()

# ---- files ---------------------------------------------------------------
LIB_CSV     = "data.csv"
OOS_CSV     = "out_of_sample_library.csv"
FID_CSV     = "fidelity_results.csv"
DEEP_CSV    = "deep_point_resolve_results.csv"
SCAN_CSV    = "forward_model_scan_powerlaw.csv"
MASSMODELS  = "MassModels_Lelli2016c.mrt"
SELECTED    = "selected_galaxies.csv"

OUT_BUDGET  = "stage6_budget.csv"
OUT_RESID   = "stage6_map_residuals.csv"
OUT_PNG     = "stage6_gate.png"

# ---- gate thresholds -----------------------------------------------------
TOL_BRIDGE   = 1e-3     # percent; anchor agreement across grids
TOL_CALIB    = 1e-3     # percent; hardcoded CALIB vs re-solved
TOL_GAUGE    = 1e-4     # relative; gauge law residual
MAX_MAP_V    = 1.0      # percent IN V; map error after sensitivity weighting
MAX_BUDGET_V = 5.0      # percent; total velocity-level budget

results = []            # (test, passed, detail)
def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))
    return ok

print("=" * 78)
print("  STAGE 6 GATE")
print("=" * 78)

# =========================================================================
# A + B.  ANCHORS AND GAUGE
# =========================================================================
print("\n--- A. ANCHOR CONSTANTS ---")

def _bc_factory(xeps):
    def _bc(ya, yb, p):
        return np.array([ya[0]-xeps, ya[1]-1.0, ya[3], yb[0], yb[2]])
    return _bc

def _guess(xg):
    a = 2.0**0.25 - 1.0
    s = xg*(1+a*xg**2)**(-4)
    M = np.zeros_like(xg); M[1:] = cumulative_trapezoid(s**2, xg)
    vp = M/xg**2; vp[0] = 0.0
    v = -(trapz(vp, xg) - cumulative_trapezoid(vp, xg, initial=0.0))
    y0 = np.zeros((4, xg.size))
    y0[0] = s; y0[1] = np.gradient(s, xg); y0[2] = v; y0[3] = vp
    return y0

def _core_radius(x, s):
    rho = (s/x)**2; half = 0.5*rho[0]
    i = np.where(rho < half)[0][0]
    return x[i-1] + (half-rho[i-1])/(rho[i]-rho[i-1])*(x[i]-x[i-1])

def isolated(kind, xeps, xmax, n, tol=1e-8):
    """Solve the isolated soliton. Retries with a looser tol and a bigger node
    budget before giving up, and reports WHY it failed rather than returning a
    bare None (a silent drop-out is what made the v1 grid checks vacuous)."""
    xg = np.linspace(xeps, xmax, n) if kind == 'lin' else np.geomspace(xeps, xmax, n)
    rhs = lambda x, y, p: [y[1], 2*(y[2]-p[0])*y[0], y[3],
                           y[0]**2/x**2 - (2/x)*y[3]]
    last = None
    for tl, mx in ((tol, 1_000_000), (tol*100, 1_000_000), (1e-6, 2_000_000)):
        sol = solve_bvp(rhs, _bc_factory(xeps), xg, _guess(xg), p=[-0.682],
                        tol=tl, max_nodes=mx)
        last = sol
        if sol.success:
            return (float(sol.p[0]), _core_radius(sol.x, sol.y[0]),
                    trapz(sol.y[0]**2, sol.x), tl, len(sol.x))
    print(f"      solve failed: status={last.status} nodes={len(last.x)} "
          f"msg={last.message[:60]}")
    return None

# Mixed grid families and several X_MAX values. The gauge law needs at least
# three distinct X_MAX to be a real test (fit from two, predict the rest), and
# grid-independence needs at least two families. Linspace variants are included
# so both checks remain testable even if geomspace fails on a given scipy build.
GRIDS = [
    ("library  linspace  1e-4, 40,  N=4000",  'lin', 1e-4,  40.0,  4000),
    ("linspace 1e-4, 80,  N=8000",            'lin', 1e-4,  80.0,  8000),
    ("linspace 1e-4, 160, N=16000",           'lin', 1e-4, 160.0, 16000),
    ("linspace 1e-4, 320, N=32000",           'lin', 1e-4, 320.0, 32000),
    ("baseline geomspace 1e-6, 200, N=2500",  'geo', 1e-6, 200.0,  2500),
    ("refined  geomspace 1e-7, 400, N=8000",  'geo', 1e-7, 400.0,  8000),
    ("refined  geomspace 1e-8, 800, N=24000", 'geo', 1e-8, 800.0, 24000),
]
MIN_GRIDS = 3          # quorum: below this, A and B ABORT rather than pass

print(f"  {'grid':<40}{'eps0':>13}{'xc0':>13}{'mu0':>13}{'tol':>9}{'nodes':>8}")
anch, fam = {}, set()
for lab, k, a, b, n in GRIDS:
    r = isolated(k, a, b, n)
    if r is None:
        print(f"  {lab:<40}  SOLVE FAILED"); continue
    anch[(lab, b)] = r[:3]; fam.add(k)
    print(f"  {lab:<40}{r[0]:>13.7f}{r[1]:>13.7f}{r[2]:>13.7f}"
          f"{r[3]:>9.0e}{r[4]:>8d}")

# QUORUM GUARD. In v1 three of four grids failed and the spread checks passed
# on a single value. A one-element spread is 0 by construction and proves
# nothing, so refuse to score these checks without a real quorum.
n_ok = len(anch)
print(f"\n  grids converged: {n_ok}/{len(GRIDS)}, families: {sorted(fam)}")
if n_ok < MIN_GRIDS:
    check(f"grid quorum (>= {MIN_GRIDS} grids converged)", False,
          f"only {n_ok} converged; A and B are NOT testable")
    QUORUM = False
else:
    check(f"grid quorum (>= {MIN_GRIDS} grids converged)", True, f"{n_ok} converged")
    QUORUM = True

xc_all = np.array([v[1] for v in anch.values()])
mu_all = np.array([v[2] for v in anch.values()])
br_all = xc_all * mu_all
spread_xc = 100*(xc_all.max()/xc_all.min() - 1)
spread_mu = 100*(mu_all.max()/mu_all.min() - 1)
spread_br = 100*(br_all.max()/br_all.min() - 1)

print()
if QUORUM:
    check("x_c0 grid-independent",  spread_xc < TOL_BRIDGE, f"spread {spread_xc:.5f}%")
    check("mu_0 grid-independent",  spread_mu < TOL_BRIDGE, f"spread {spread_mu:.5f}%")
    check("bridge mu_0*x_c0 grid-independent", spread_br < TOL_BRIDGE,
          f"spread {spread_br:.5f}%")
else:
    print("  SKIPPED: grid-independence needs a quorum")

# hardcoded values in forward_model.py
CALIB_MU0, CALIB_XC0 = 2.062237455, 1.299271438
xc_ref, mu_ref = float(np.median(xc_all)), float(np.median(mu_all))
d_xc = 100*(CALIB_XC0/xc_ref - 1); d_mu = 100*(CALIB_MU0/mu_ref - 1)
d_br = 100*((CALIB_MU0*CALIB_XC0)/(mu_ref*xc_ref) - 1)
check("hardcoded CALIB_XC0 matches re-solve", abs(d_xc) < TOL_CALIB, f"{d_xc:+.6f}%")
check("hardcoded CALIB_MU0 matches re-solve", abs(d_mu) < TOL_CALIB, f"{d_mu:+.6f}%")
check("hardcoded bridge matches re-solve",    abs(d_br) < TOL_CALIB, f"{d_br:+.6f}%")

print("\n--- B. GAUGE LAW (replaces the phantom resolution term) ---")
# eps(X_MAX) = eps_inf + mu_0 / X_MAX.  Fit eps_inf from the two most refined
# grids only, then PREDICT the others.  No free parameters left over.
if not QUORUM or len({b for _, b in anch}) < 3:
    check("eps gauge law testable (>= 3 distinct X_MAX)", False,
          f"only {len({b for _, b in anch})} distinct X_MAX converged")
    eps_inf = float('nan')
else:
  pts = sorted([(b, v[0]) for (lab, b), v in anch.items()])
  Xs = np.array([p[0] for p in pts]); Es = np.array([p[1] for p in pts])
  eps_inf = float(np.mean(Es[-2:] - mu_ref/Xs[-2:]))   # from the 2 finest grids
  pred = eps_inf + mu_ref/Xs
  # Score ONLY the grids not used to fit eps_inf: those are genuine predictions.
  held = np.arange(len(Xs)) < len(Xs)-2
  resid = np.abs(pred - Es)
  print(f"  eps_inf (gauge-free eigenvalue) = {eps_inf:.8f}   "
        f"(fit from the 2 largest X_MAX; the rest are HELD-OUT predictions)")
  print(f"  {'X_MAX':>8}{'measured eps':>16}{'predicted eps':>16}{'|resid|':>12}   role")
  for X, e, p_, r_, h in zip(Xs, Es, pred, resid, held):
      print(f"  {X:>8.0f}{e:>16.7f}{p_:>16.7f}{r_:>12.2e}   "
            f"{'held-out' if h else 'fitted'}")
  check("eps gauge law holds on HELD-OUT grids",
        resid[held].max() < TOL_GAUGE if held.any() else False,
        f"max held-out resid {resid[held].max():.2e}" if held.any()
        else "no held-out grids")
print("  => eps_0 spread is gauge, not error. Contributes 0 to the budget.")

# =========================================================================
# C.  MAP FIT ACCURACY
# =========================================================================
print("\n--- C. CORRECTION MAP ACCURACY ---")
sys.path.insert(0, os.getcwd())
try:
    import forward_model as FM
except Exception as e:
    print(f"  cannot import forward_model.py: {e}")
    sys.exit(1)

cmap = FM.CorrectionMap(LIB_CSV)
print(f"  map: degree {cmap.degree}, {len(cmap.trips)} terms, "
      f"lib hash {cmap.lib_hash}"
      + (f", loaded from cache" if cmap.cached_from else ", refitted from library"))

def map_resid(path, label):
    d = pd.read_csv(path)
    d = d[d['valid'] == 1] if 'valid' in d.columns else d
    fr_p, frho_p, inbox = cmap(d['Xi'].values, d['fb_core'].values, d['eta'].values)
    r_fr = 100*(fr_p/d['f_r'].values - 1)
    r_frho = 100*(frho_p/d['f_rho'].values - 1)
    m = np.asarray(inbox, dtype=bool)
    out = pd.DataFrame(dict(Xi=d['Xi'], fb_core=d['fb_core'], eta=d['eta'],
                            f_r_true=d['f_r'], f_r_map=fr_p, resid_fr_pct=r_fr,
                            f_rho_true=d['f_rho'], f_rho_map=frho_p,
                            resid_frho_pct=r_frho, in_box=m, source=label))
    return out[m]

ins = map_resid(LIB_CSV, 'in_sample')
oos = map_resid(OOS_CSV, 'out_of_sample')
allr = pd.concat([ins, oos], ignore_index=True)
allr.to_csv(OUT_RESID, index=False)

print(f"  {'set':<16}{'N':>6}{'rms f_r':>10}{'p95 f_r':>10}{'max f_r':>10}"
      f"{'rms frho':>11}{'p95 frho':>11}{'max frho':>11}")
stat = {}
for lab, d in (('in-sample', ins), ('out-of-sample', oos)):
    a, b = np.abs(d.resid_fr_pct), np.abs(d.resid_frho_pct)
    stat[lab] = (np.sqrt((a**2).mean()), np.percentile(a, 95), a.max(),
                 np.sqrt((b**2).mean()), np.percentile(b, 95), b.max())
    s = stat[lab]
    print(f"  {lab:<16}{len(d):>6}{s[0]:>10.4f}{s[1]:>10.4f}{s[2]:>10.4f}"
          f"{s[3]:>11.4f}{s[4]:>11.4f}{s[5]:>11.4f}")

oos_p95_fr, oos_p95_frho = stat['out-of-sample'][1], stat['out-of-sample'][4]
# v1 tested the RAW map percentage, which is not the quantity that matters.
# A 1.3% error in f_rho is 1.3 * 0.2455 = 0.32% in V. Deferred to section G,
# where the sensitivities are known; recorded here for the record.
print(f"  raw out-of-sample p95: f_r {oos_p95_fr:.4f}%, f_rho {oos_p95_frho:.4f}%"
      "   -> scored in V units in section G")

# restrict to the sample's operating region (set in section E, provisional here)
OPS_ETA = (0.75, 2.5); OPS_FB = (0.0, 0.8); OPS_XI = (0.0, 0.0)
ops = allr[(allr.eta.between(*OPS_ETA)) & (allr.fb_core.between(*OPS_FB))
           & (allr.Xi <= 1e-9)]
if len(ops):
    a, b = np.abs(ops.resid_fr_pct), np.abs(ops.resid_frho_pct)
    map_ops_fr, map_ops_frho = np.percentile(a, 95), np.percentile(b, 95)
    print(f"  restricted to Xi=0, eta in {OPS_ETA}, fb <= 0.8  (N={len(ops)}): "
          f"p95 f_r = {map_ops_fr:.4f}%,  p95 f_rho = {map_ops_frho:.4f}%")
else:
    map_ops_fr = map_ops_frho = float('nan')
    print("  WARNING: no library points inside the operating region")

# =========================================================================
# D.  PROFILE FIDELITY (merged)
# =========================================================================
print("\n--- D. PROFILE FIDELITY (merged with recovered deep points) ---")
fid = pd.read_csv(FID_CSV)
if os.path.exists(DEEP_CSV):
    fid = pd.concat([fid, pd.read_csv(DEEP_CSV)], ignore_index=True)
    print(f"  merged {DEEP_CSV}: {len(fid)} points total")
else:
    print(f"  WARNING: {DEEP_CSV} not found; deep points missing. "
          "Run deep_point_resolve.py first.")
fid = fid.drop_duplicates(subset=['Xi', 'fb', 'eta'], keep='last')

deep_pts = [(0.0, 0.8, 2.0), (0.0, 0.5, 5.0), (0.0, 0.8, 5.0), (0.5, 0.8, 1.5)]
have = {(round(r.Xi, 4), round(r.fb, 4), round(r.eta, 4)) for r in fid.itertuples()}
missing = [p for p in deep_pts if p not in have]
check("all four deepest-compression points present", not missing,
      "none missing" if not missing else f"missing {missing}")

f0 = fid[(fid.Xi <= 1e-9)].sort_values(['fb', 'eta'])
print(f"  {'fb':>6}{'eta':>7}{'V_rms%':>9}{'V_max%':>9}{'shape%':>9}")
for r in f0.itertuples():
    print(f"  {r.fb:>6.1f}{r.eta:>7.1f}{r.V_rms_pct:>9.2f}"
          f"{r.V_max_pct:>9.2f}{r.shape_maxpct:>9.2f}")

ops_fid = f0[f0.eta.between(*OPS_ETA)]
fid_ops = float(ops_fid.V_rms_pct.max()) if len(ops_fid) else float('nan')
print(f"  worst V_rms inside the operating band eta in {OPS_ETA}: {fid_ops:.2f}%")

# =========================================================================
# E.  SAMPLE OPERATING REGION
# =========================================================================
print("\n--- E. OPERATING REGION OF THE SPARC SAMPLE ---")
scan = pd.read_csv(SCAN_CSV)
v = scan[(scan.m22 == 1.0) & (scan.in_box == 1)]
n_gal_total = scan.galaxy.nunique()
n_gal_valid = v.galaxy.nunique()
print(f"  scan grid: {len(scan)} rows, {n_gal_total} galaxies, "
      f"m22 values {sorted(scan.m22.unique())}")
print(f"  at m22 = 1 with in_box = 1: {len(v)} rows, {n_gal_valid} galaxies")
print(f"  {'quantity':<12}" + "".join(f"{q:>9}" for q in ['p0','p5','p25','p50','p75','p95','p100']))
for col in ('eta', 'fb_core'):
    qs = [np.percentile(v[col], q) for q in (0, 5, 25, 50, 75, 95, 100)]
    print(f"  {col:<12}" + "".join(f"{x:>9.3f}" for x in qs))

eta_p95 = np.percentile(v.eta, 95)
check("sample eta inside the fidelity-tested band",
      eta_p95 <= OPS_ETA[1], f"p95 eta = {eta_p95:.3f} (band top {OPS_ETA[1]})")

# domain-wall accounting across all m22
print("\n  domain-wall accounting (galaxies with >=1 in_box row):")
for m in sorted(scan.m22.unique()):
    s = scan[scan.m22 == m]
    print(f"    m22 = {m:<5}  {s[s.in_box==1].galaxy.nunique():>3} / {n_gal_total}")

# =========================================================================
# F.  VELOCITY SENSITIVITY (measured, not derived)
# =========================================================================
print("\n--- F. VELOCITY SENSITIVITY TO MAP ERROR ---")

class PerturbedMap:
    """Wraps CorrectionMap and multiplies its outputs by (1+d_fr), (1+d_frho).

    Used to finite-difference dV/V with respect to map error using
    forward_model.py itself, so no analytic propagation is asserted here.
    """
    def __init__(self, base, d_fr=0.0, d_frho=0.0):
        self.base, self.d_fr, self.d_frho = base, d_fr, d_frho
        for a in ('degree', 'trips', 'lib_hash', 'library_path'):
            setattr(self, a, getattr(base, a, None))
    def library(self):
        return self.base.library()
    def __call__(self, Xi, fb, eta):
        fr, frho, ib = self.base(Xi, fb, eta)
        return fr*(1+self.d_fr), frho*(1+self.d_frho), ib

gals = FM.read_massmodels(MASSMODELS)
try:
    keep = set(pd.read_csv(SELECTED)['Galaxy'])
    gals = {k: g for k, g in gals.items() if k in keep}
except Exception:
    pass

DELTA = 0.01     # 1% perturbation on the map output
probe = [n for n in v.galaxy.unique() if n in gals][:8]
print(f"  probing {len(probe)} galaxies at m22 = 1, delta = {100*DELTA:.0f}%")
print(f"  {'galaxy':<12}{'dV/V per 1% f_r':>18}{'dV/V per 1% f_rho':>20}")
sens_fr, sens_frho = [], []
for nm in probe:
    g = gals[nm]
    row = v[v.galaxy == nm].iloc[len(v[v.galaxy == nm])//2]
    th = dict(m22=1.0, log10_Msol0=float(row.log10_Msol0), log10_rn=1.0,
              alpha=FM.ALPHA_FIDUCIAL, Yd=0.5, Yb=0.7)
    try:
        th['log10_rn'], th['alpha'] = FM.close_halo(g, th, cmap)
        base = FM.forward_model(g, th, cmap, apply_correction=True)
        if not base.get('valid', False):
            continue
        V0 = np.asarray(base['V_model'], dtype=float)
        out = []
        for d_fr, d_frho in ((DELTA, 0.0), (0.0, DELTA)):
            pm = PerturbedMap(cmap, d_fr, d_frho)
            r = FM.forward_model(g, th, pm, apply_correction=True)
            V1 = np.asarray(r['V_model'], dtype=float)
            ok = (V0 > 1e-6) & np.isfinite(V0) & np.isfinite(V1)
            out.append(np.sqrt(np.mean(((V1[ok]-V0[ok])/V0[ok])**2))*100 / (100*DELTA))
        sens_fr.append(out[0]); sens_frho.append(out[1])
        print(f"  {nm:<12}{out[0]:>18.4f}{out[1]:>20.4f}")
    except Exception as e:
        print(f"  {nm:<12}  skipped ({type(e).__name__}: {e})")

S_fr = float(np.median(sens_fr)) if sens_fr else float('nan')
S_frho = float(np.median(sens_frho)) if sens_frho else float('nan')
print(f"  median sensitivity: dV/V = {S_fr:.4f} x (df_r/f_r), "
      f"{S_frho:.4f} x (df_rho/f_rho)")

# =========================================================================
# G.  ERROR BUDGET
# =========================================================================
print("\n--- G. VELOCITY-LEVEL ERROR BUDGET ---")
MASS_SEAM = 1.98      # % , mu0_BVP/mu0_Schive - 1, from forward_model.py header
QUAD_ERR  = 0.225     # % , forward_model.py line 1285 geomspace quadrature

terms = [
    ("map interpolation (f_r)",   map_ops_fr,   S_fr,   "C, restricted to operating region"),
    ("map interpolation (f_rho)", map_ops_frho, S_frho, "C, restricted to operating region"),
    ("profile fidelity",          fid_ops,      1.0,    "D, worst V_rms in band"),
    ("BVP-to-Schive mass seam",   MASS_SEAM,    0.5,    "common-mode, cancels in the difference"),
    ("disk-mass quadrature",      QUAD_ERR,     1.0,    "forward_model.py:1285"),
    ("grid / eigenvalue",         0.0,          0.0,    "gauge artifact, see B"),
]
print(f"  {'term':<28}{'size %':>9}{'dV/V per unit':>15}{'V contrib %':>13}  note")
contribs = []
for name, size, sens, note in terms:
    c = (size*sens) if (size == size and sens == sens) else float('nan')
    contribs.append((name, size, sens, c, note))
    print(f"  {name:<28}{size:>9.3f}{sens:>15.4f}{c:>13.3f}  {note}")

indep = [c for n, s, se, c, note in contribs if c == c and 'common-mode' not in note]
total = float(np.sqrt(np.sum(np.square(indep))))
total_all = float(np.sqrt(np.sum(np.square([c for *_, c, _ in contribs if c == c]))))
print(f"\n  quadrature total, excluding common-mode : {total:.3f} % in V")
print(f"  quadrature total, including common-mode : {total_all:.3f} % in V")

check("total budget below threshold", total < MAX_BUDGET_V,
      f"{total:.3f}% < {MAX_BUDGET_V}%")

# ---- EFFECT SIZE ----------------------------------------------------
# v1 used the NGC0024 disk-mass fix (f_r 0.904 -> 0.850, 5.97%) as the effect
# size. That was WRONG: it measures how much a BUG FIX moved f_r, not how much
# the correction differs from the uncorrected arm. Paper 2's baseline sets
# f_r = f_rho = 1 by definition, so the effect is the deviation from unity,
# taken from the scan at the sample's own operating point.
dfr_pct = 100*np.abs(v.f_r.values - 1.0)
dfrho_pct = 100*np.abs(1.0/v.f_rho.values - 1.0)
print("\n  correction magnitude vs the uncorrected baseline (f_r = f_rho = 1):")
print(f"  {'quantity':<16}{'p25':>9}{'median':>9}{'p95':>9}")
for nm_, a_ in (('|f_r - 1|', dfr_pct), ('|1/f_rho - 1|', dfrho_pct)):
    print(f"  {nm_:<16}" + "".join(f"{np.percentile(a_, q):>9.2f}" for q in (25, 50, 95)))

def effect_in_V(q):
    return float(np.hypot(np.percentile(dfr_pct, q)*S_fr,
                          np.percentile(dfrho_pct, q)*S_frho))

eff_p25, eff_med, eff_p95 = effect_in_V(25), effect_in_V(50), effect_in_V(95)
print(f"\n  effect in V:  p25 {eff_p25:.2f}%   median {eff_med:.2f}%   p95 {eff_p95:.2f}%")
print(f"  budget in V:  {total:.2f}%")
print(f"  effect/budget:  p25 {eff_p25/total:.2f}x   median {eff_med/total:.2f}x"
      f"   p95 {eff_p95/total:.2f}x")

EFFECT_FR, effect_V = float(np.percentile(dfr_pct, 50)), eff_med
snr = eff_med/total if total > 0 else float('inf')
check("correction effect exceeds the budget (median galaxy)", snr > 2.0,
      f"effect/budget = {snr:.2f}x")
# The pessimistic tail matters too: if the weakest quartile is buried in the
# budget, Stage 8 will see a correlation driven by the floor, not the physics.
check("correction effect exceeds the budget (pessimistic p25)",
      eff_p25/total > 1.0,
      f"p25 effect/budget = {eff_p25/total:.2f}x "
      f"(below 1.0 means the weakest quartile is unmeasurable)")

# map interpolation, now scored in V units
map_V = float(np.hypot(oos_p95_fr*S_fr, oos_p95_frho*S_frho))
check("map interpolation error small in V units", map_V < MAX_MAP_V,
      f"global out-of-sample p95 = {map_V:.3f}% in V "
      f"(threshold {MAX_MAP_V}%); operating-region subset is smaller")

with open(OUT_BUDGET, 'w', newline='') as f:
    w = csv.writer(f)
    w.writerow(['term', 'size_pct', 'dV_per_unit', 'V_contrib_pct', 'note'])
    for row in contribs:
        w.writerow([row[0], f'{row[1]:.4f}', f'{row[2]:.4f}',
                    f'{row[3]:.4f}' if row[3] == row[3] else 'nan', row[4]])
    w.writerow(['TOTAL_excl_common_mode', '', '', f'{total:.4f}', 'quadrature sum'])
    w.writerow(['TOTAL_incl_common_mode', '', '', f'{total_all:.4f}', 'quadrature sum'])
    w.writerow(['effect_p25', '', '', f'{eff_p25:.4f}', 'correction vs uncorrected, p25'])
    w.writerow(['effect_median', f'{EFFECT_FR:.4f}', '', f'{eff_med:.4f}',
                'correction vs uncorrected, median galaxy'])
    w.writerow(['effect_p95', '', '', f'{eff_p95:.4f}', 'correction vs uncorrected, p95'])
print(f"\n  wrote {OUT_BUDGET} and {OUT_RESID}")

# =========================================================================
# FIGURE
# =========================================================================
try:
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))

    ax[0].scatter(ins.eta, np.abs(ins.resid_fr_pct), s=8, alpha=.35,
                  label=f'in-sample (N={len(ins)})', color='#7570b3')
    ax[0].scatter(oos.eta, np.abs(oos.resid_fr_pct), s=16, alpha=.75,
                  label=f'out-of-sample (N={len(oos)})', color='#d95f02')
    ax[0].axvspan(*OPS_ETA, color='green', alpha=.10, label='sample operating band')
    ax[0].set_yscale('log'); ax[0].set_xlabel(r'$\eta$')
    ax[0].set_ylabel(r'$|\Delta f_r|$  [%]')
    ax[0].set_title('Chebyshev map residual'); ax[0].legend(fontsize=7); ax[0].grid(alpha=.3)

    ax[1].scatter(v.eta, v.fb_core, s=22, alpha=.8, color='#1b9e77',
                  edgecolor='k', lw=.4)
    ax[1].axhline(0.8, color='crimson', ls='--', lw=1.6, label=r'domain wall $f_b=0.8$')
    ax[1].axvspan(*OPS_ETA, color='green', alpha=.10)
    ax[1].set_xlabel(r'$\eta$'); ax[1].set_ylabel(r'$f_{b,\rm core}$')
    ax[1].set_title(f'SPARC operating region\n(m22=1, in_box, {n_gal_valid}/{n_gal_total} galaxies)')
    ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)

    nm = [c[0] for c in contribs if c[3] == c[3] and c[3] > 0]
    vl = [c[3] for c in contribs if c[3] == c[3] and c[3] > 0]
    ax[2].barh(nm, vl, color='#8c6d31', alpha=.85)
    ax[2].axvline(total, color='crimson', ls='--', lw=1.6,
                  label=f'total {total:.2f}%')
    ax[2].axvspan(eff_p25, eff_p95, color='#1b9e77', alpha=.18,
                  label=f'effect p25-p95')
    ax[2].axvline(eff_med, color='#1b9e77', ls='-', lw=2,
                  label=f'effect median {eff_med:.2f}%')
    ax[2].set_xlabel('contribution to $V$  [%]')
    ax[2].set_title('Stage 6 error budget')
    ax[2].legend(fontsize=8); ax[2].grid(alpha=.3, axis='x')
    ax[2].tick_params(axis='y', labelsize=7)

    plt.tight_layout(); plt.savefig(OUT_PNG, dpi=130, bbox_inches='tight')
    print(f"  wrote {OUT_PNG}")
except Exception as e:
    print(f"  figure skipped: {type(e).__name__}: {e}")

# =========================================================================
# VERDICT
# =========================================================================
print("\n" + "=" * 78)
npass = sum(1 for _, ok, _ in results if ok)
for name, ok, detail in results:
    if not ok:
        print(f"  FAILED: {name}   {detail}")
print(f"  STAGE 6 GATE: {npass}/{len(results)} checks passed")
print("  VERDICT: " + ("PASS, Stage 7 may proceed"
                       if npass == len(results) else "FAIL, do not start Stage 7"))
print(f"  elapsed {time.time()-t_start:.1f}s")
print("=" * 78)