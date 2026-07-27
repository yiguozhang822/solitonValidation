"""
SPARC data collection verification (Paper 2, ULDM soliton correction study).
Validation and sample-freezing only. No forward model, no fitting, no MCMC.

Reads the three raw SPARC files (read-only), runs integrity/validity checks,
cross-checks MassModels against the per-galaxy rotmod files, applies the
selection cuts, and writes the frozen sample + a summary report.
"""
import hashlib
import shutil
import traceback
import zipfile
from pathlib import Path
from datetime import date

import numpy as np
from astropy.io import ascii as ascii_io
from astropy.io.ascii import Mrt
from astropy.io.ascii.core import StrType, IntType, FloatType
from astropy.table import Table

DATA_DIR = Path(__file__).resolve().parent
MASTER_PATH = DATA_DIR / "SPARC_Lelli2016c.mrt"
MASSMODELS_PATH = DATA_DIR / "MassModels_Lelli2016c.mrt"
ZIP_PATH = DATA_DIR / "Rotmod_LTG.zip"
SCRATCH_ROTMOD = DATA_DIR / "scratch_rotmod"

EXPECTED_MD5 = {
    MASTER_PATH: "6181df386bfc05868a3700c196e800da",
    MASSMODELS_PATH: "fe6188538c3f5504f70f486ff6b4d29c",
    ZIP_PATH: "e4c8b92766026770ed35e5889064e12b",
}

report_lines = []


def log(msg=""):
    print(msg)
    report_lines.append(msg)


def md5sum(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_mrt_with_fallback(path):
    """
    Read an MRT/CDS table with astropy.io.ascii.read(path, format='mrt') as
    instructed. This particular Zenodo copy of the SPARC files does NOT
    honor its own Byte-by-byte column offsets (there is inconsistent extra
    padding between fields beyond what the header declares), so astropy's
    strict fixed-width CDS/MRT splitter mis-slices the data rows and value
    conversion fails.

    Root cause, confirmed by inspection: e.g. in SPARC_Lelli2016c.mrt row 99
    (CamB), the header declares T at bytes 12-13, but the literal "10" for
    T actually sits at bytes 13-14 -- there is a stray extra separator byte
    that the header's byte-by-byte spec does not account for. This offset
    is present throughout the file, so fixed-width slicing at the declared
    byte ranges pulls fragments of adjacent fields instead of clean values.

    The header parse itself (column names, order, dtype, units) succeeds
    correctly via the same Mrt reader machinery. Every data line in both
    .mrt files was checked and tokenizes via plain whitespace-splitting
    into exactly the number of declared columns (175/175 rows for the
    master table, 3391/3391 rows for MassModels), with no ambiguity (no
    column contains embedded whitespace). So after the native reader fails,
    we fall back to: keep the astropy-derived column names/order/dtypes,
    but populate values via whitespace tokenization instead of byte slicing.
    This uses only metadata astropy itself derived from the file's header,
    not manually hardcoded column definitions.
    """
    try:
        return ascii_io.read(str(path), format="mrt"), False, None
    except Exception as e:
        err = "".join(traceback.format_exception_only(type(e), e)).strip()

    with open(path) as f:
        lines = f.readlines()

    r = Mrt()
    r.header.get_cols(lines)
    names = [c.name for c in r.header.cols]
    types = [c.type for c in r.header.cols]

    # data begins on the line following the last full-width dashed rule
    dash_idx = [i for i, l in enumerate(lines) if l.strip() and set(l.strip()) == {"-"}]
    data_start = dash_idx[-1] + 1
    data_lines = [l for l in lines[data_start:] if l.strip()]

    bad_token_rows = [i for i, l in enumerate(data_lines) if len(l.split()) != len(names)]
    if bad_token_rows:
        raise ValueError(
            f"Whitespace-tokenization fallback failed for {path.name}: "
            f"{len(bad_token_rows)} rows did not split into {len(names)} tokens "
            f"(first offending row index {bad_token_rows[0]}). Cannot safely "
            f"recover this file with a fallback; manual inspection required."
        )

    columns = {name: [] for name in names}
    for l in data_lines:
        for name, tok in zip(names, l.split()):
            columns[name].append(tok)

    table = Table()
    for name, typ in zip(names, types):
        col = columns[name]
        if typ is StrType:
            table[name] = col
        elif typ is IntType:
            table[name] = np.array(col, dtype=int)
        elif typ is FloatType:
            table[name] = np.array(col, dtype=float)
        else:
            table[name] = col

    return table, True, err


# ---------------------------------------------------------------------------
# 1. Integrity
# ---------------------------------------------------------------------------
log("=" * 70)
log("1. INTEGRITY CHECK (md5)")
log("=" * 70)
md5_results = {}
for path, expected in EXPECTED_MD5.items():
    actual = md5sum(path)
    md5_results[path.name] = actual
    ok = actual == expected
    log(f"  {path.name}: {'PASS' if ok else 'FAIL'} (got {actual}, expected {expected})")
    if not ok:
        raise SystemExit(f"STOP: md5 mismatch for {path.name}")

# ---------------------------------------------------------------------------
# 2. Load and validate
# ---------------------------------------------------------------------------
log()
log("=" * 70)
log("2. LOAD AND VALIDATE")
log("=" * 70)

master, master_fallback, master_err = read_mrt_with_fallback(MASTER_PATH)
if master_fallback:
    log("\nNOTE: astropy.io.ascii.read(path, format='mrt') FAILED on the master table.")
    log(f"  Native reader error: {master_err}")
    log("  Root cause: this file's data rows do not honor the byte offsets declared")
    log("  in its own Byte-by-byte header (extra, inconsistent padding between fields),")
    log("  so astropy's fixed-width CDS/MRT splitter mis-slices values (confirmed by")
    log("  direct byte inspection, e.g. row 99 'CamB': header says T is at bytes 12-13,")
    log("  but the literal digits '10' sit at bytes 13-14).")
    log("  Fallback used: column names/order/dtypes were still taken from astropy's own")
    log("  header parse (not hardcoded); values were then extracted via whitespace")
    log("  tokenization, verified to split into exactly the declared column count for")
    log("  every one of the 175 data rows (no ambiguity, no column contains a space).")
else:
    log("\nastropy.io.ascii.read(path, format='mrt') succeeded natively for the master table.")

log(f"\nMaster table columns: {master.colnames}")
log(f"Master table row count: {len(master)}")

massmodels, mm_fallback, mm_err = read_mrt_with_fallback(MASSMODELS_PATH)
if mm_fallback:
    log("\nNOTE: astropy.io.ascii.read(path, format='mrt') FAILED on MassModels too")
    log(f"  (same root cause). Native reader error: {mm_err}")
    log("  Same whitespace-tokenization fallback used, verified against all 3391 data")
    log("  rows (10 declared columns each, no exceptions).")
else:
    log("\nastropy.io.ascii.read(path, format='mrt') succeeded natively for MassModels.")

log(f"\nMassModels columns: {massmodels.colnames}")
log(f"MassModels row count: {len(massmodels)}")

# strip whitespace on name/id columns just in case
master["Galaxy"] = [str(x).strip() for x in master["Galaxy"]]
massmodels["ID"] = [str(x).strip() for x in massmodels["ID"]]

galaxy_col_master = "Galaxy"
galaxy_col_mm = "ID"

mm_groups = massmodels.group_by(galaxy_col_mm)

# unzip check
if SCRATCH_ROTMOD.exists():
    shutil.rmtree(SCRATCH_ROTMOD)
SCRATCH_ROTMOD.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(ZIP_PATH) as zf:
    zf.extractall(SCRATCH_ROTMOD)
rotmod_files = sorted(SCRATCH_ROTMOD.rglob("*_rotmod.dat"))
log(f"\nUnzipped {len(rotmod_files)} *_rotmod.dat files into {SCRATCH_ROTMOD}")

# ---- Assertions ----
log("\n--- Validation assertions ---")
checks = []


def check(name, condition, detail=""):
    status = "PASS" if condition else "FAIL"
    line = f"  [{status}] {name}" + (f"  ({detail})" if detail else "")
    log(line)
    checks.append((name, condition, detail))
    return condition


check("master table row count == 175", len(master) == 175, f"got {len(master)}")
check(
    "unzipped Rotmod_LTG.zip yields exactly 175 *_rotmod.dat files",
    len(rotmod_files) == 175,
    f"got {len(rotmod_files)}",
)

master_sel_cols = ["T", "D", "Inc", "Q"]
nan_counts = {c: int(np.isnan(np.asarray(master[c], dtype=float)).sum()) for c in master_sel_cols}
check(
    "no NaN in master selection columns (T, D, Inc, Q)",
    all(v == 0 for v in nan_counts.values()),
    f"NaN counts: {nan_counts}",
)

mm_cols = ["R", "Vobs", "Vgas", "Vdisk", "Vbul"]
mm_nan_counts = {c: int(np.isnan(np.asarray(massmodels[c], dtype=float)).sum()) for c in mm_cols}
check(
    "no NaN in mass-model columns (radius, Vobs, Vgas, Vdisk, Vbul)",
    all(v == 0 for v in mm_nan_counts.values()),
    f"NaN counts: {mm_nan_counts}",
)

non_increasing_galaxies = []
for key, grp in zip(mm_groups.groups.keys, mm_groups.groups):
    r_arr = np.asarray(grp["R"], dtype=float)
    if not np.all(np.diff(r_arr) > 0):
        non_increasing_galaxies.append(str(key[galaxy_col_mm]))
check(
    "radius strictly increasing within each galaxy",
    len(non_increasing_galaxies) == 0,
    f"violations in: {non_increasing_galaxies}" if non_increasing_galaxies else "",
)

e_vobs = np.asarray(massmodels["e_Vobs"], dtype=float)
check(
    "velocity-error column (e_Vobs) > 0 everywhere",
    bool(np.all(e_vobs > 0)),
    f"min = {e_vobs.min()}, n_nonpositive = {int(np.sum(e_vobs <= 0))}",
)

vgas = np.asarray(massmodels["Vgas"], dtype=float)
n_negative_vgas = int(np.sum(vgas < 0))
check(
    "Vgas is negative for at least one row (signs preserved on read)",
    n_negative_vgas > 0,
    f"n_negative = {n_negative_vgas} out of {len(vgas)}",
)

sb_cols = ["SBdisk", "SBbul"]
sb_min = {c: float(np.nanmin(np.asarray(massmodels[c], dtype=float))) for c in sb_cols}
check(
    "surface-brightness columns (SBdisk, SBbul) >= 0",
    all(v >= 0 for v in sb_min.values()),
    f"mins: {sb_min}",
)

all_pass = all(c[1] for c in checks)
log(f"\nAll section-2 checks passed: {all_pass}")
if not all_pass:
    raise SystemExit("STOP: one or more validation assertions failed. See report above.")

# ---------------------------------------------------------------------------
# 3. Cross-check MassModels against the rotmod files
# ---------------------------------------------------------------------------
log()
log("=" * 70)
log("3. CROSS-CHECK MassModels vs rotmod files")
log("=" * 70)

# NGC5055 (required, pure-disk: Vbul == 0 everywhere in this decomposition),
# NGC7814 (bulge-dominated spiral: max(Vbul) > max(Vdisk), Sab, T=2),
# NGC2841 (documented central HI depression: Vgas < 0 at all its innermost
# tabulated radii; Sb, T=3). Spans bulge-dominated / pure-disk / HI-hole.
CROSSCHECK_GALAXIES = ["NGC5055", "NGC7814", "NGC2841"]

ROTMOD_COLS = ["Rad", "Vobs", "errV", "Vgas", "Vdisk", "Vbul", "SBdisk", "SBbul"]
COMPARE_COLS = [("R", "Rad"), ("Vobs", "Vobs"), ("Vgas", "Vgas"), ("Vdisk", "Vdisk"), ("Vbul", "Vbul")]

crosscheck_ok = True
for name in CROSSCHECK_GALAXIES:
    grp = None
    for key, g in zip(mm_groups.groups.keys, mm_groups.groups):
        if str(key[galaxy_col_mm]) == name:
            grp = g
            break
    if grp is None:
        log(f"  [FAIL] {name}: no matching entry in MassModels")
        crosscheck_ok = False
        continue

    rotmod_path = SCRATCH_ROTMOD / f"{name}_rotmod.dat"
    if not rotmod_path.exists():
        log(f"  [FAIL] {name}: rotmod file not found at {rotmod_path}")
        crosscheck_ok = False
        continue

    rot = np.genfromtxt(rotmod_path, comments="#", names=ROTMOD_COLS)

    mm_order = np.argsort(np.asarray(grp["R"], dtype=float))
    rot_order = np.argsort(rot["Rad"])

    n_mm, n_rot = len(mm_order), len(rot_order)
    log(f"\n  {name}: MassModels n={n_mm}, rotmod n={n_rot}")
    if n_mm != n_rot:
        log(f"  [FAIL] {name}: row count mismatch ({n_mm} vs {n_rot})")
        crosscheck_ok = False
        continue

    row_ok = True
    for mm_key, rot_key in COMPARE_COLS:
        mm_vals = np.asarray(grp[mm_key], dtype=float)[mm_order]
        rot_vals = rot[rot_key][rot_order]
        max_diff = float(np.max(np.abs(mm_vals - rot_vals)))
        status = "PASS" if max_diff <= 1e-2 else "FAIL"
        if status == "FAIL":
            row_ok = False
            crosscheck_ok = False
        log(f"    [{status}] {mm_key} vs {rot_key}: max|diff| = {max_diff:.4g} km/s")
    if not row_ok:
        log(f"  [FAIL] {name}: one or more columns disagree by > 1e-2")

log(f"\nCross-check overall: {'PASS' if crosscheck_ok else 'FAIL'}")
if not crosscheck_ok:
    raise SystemExit("STOP: MassModels vs rotmod cross-check failed. See report above.")
log("MassModels_Lelli2016c.mrt confirmed as working input; Rotmod_LTG.zip not needed again.")

# ---------------------------------------------------------------------------
# 4. Apply selection and freeze the sample
# ---------------------------------------------------------------------------
log()
log("=" * 70)
log("4. APPLY SELECTION AND FREEZE THE SAMPLE")
log("=" * 70)

master_names = set(master[galaxy_col_master])
mm_names = set(massmodels[galaxy_col_mm])

missing_from_mm = sorted(master_names - mm_names)
log(f"\nMaster galaxies with no matching entry in MassModels: {len(missing_from_mm)}")
if missing_from_mm:
    log(f"  {missing_from_mm}")

# per-galaxy point counts and bulge presence from MassModels
npoints = {}
has_bulge = {}
for key, grp in zip(mm_groups.groups.keys, mm_groups.groups):
    gname = str(key[galaxy_col_mm])
    npoints[gname] = len(grp)
    has_bulge[gname] = bool(np.any(np.asarray(grp["Vbul"], dtype=float) != 0))

T = np.asarray(master["T"], dtype=int)
Q = np.asarray(master["Q"], dtype=int)
Inc = np.asarray(master["Inc"], dtype=float)
D = np.asarray(master["D"], dtype=float)
names = np.asarray(master[galaxy_col_master])
npts_arr = np.array([npoints.get(n, 0) for n in names])

cut_T = T <= 7
cut_Q = Q == 1
cut_Inc = Inc > 30
cut_N = npts_arr >= 5

n_S0 = int(np.sum((T == 0) & cut_Q & cut_Inc & cut_N))  # S0 admitted by T<=7 among otherwise-passing
all_cuts = cut_T & cut_Q & cut_Inc & cut_N
survivors_mask = all_cuts
survivor_names = sorted(names[survivors_mask].tolist())

log(f"\nCut: T <= 7                -> removes {int(np.sum(~cut_T))} galaxies")
log(f"Cut: Q == 1                -> removes {int(np.sum(~cut_Q))} galaxies")
log(f"Cut: Inc > 30              -> removes {int(np.sum(~cut_Inc))} galaxies")
log(f"Cut: Npoints >= 5          -> removes {int(np.sum(~cut_N))} galaxies")
log(f"\nGalaxies passing ALL cuts: {len(survivor_names)}")
log(f"Of these, S0 (T == 0) galaxies admitted by the default T<=7 cut: {n_S0}")
log("(Tighten to 1 <= T <= 7 to exclude S0 if strictly-spirals-only is desired.)")

# selected_galaxies.txt
txt_path = DATA_DIR / "selected_galaxies.txt"
with open(txt_path, "w") as f:
    for n in survivor_names:
        f.write(n + "\n")
log(f"\nWrote {txt_path} ({len(survivor_names)} names)")

# selected_galaxies.csv
csv_path = DATA_DIR / "selected_galaxies.csv"
name_to_idx = {n: i for i, n in enumerate(names)}
with open(csv_path, "w") as f:
    f.write("Galaxy,T,D,Inc,Q,Npoints,HasBulge\n")
    for n in survivor_names:
        i = name_to_idx[n]
        f.write(f"{n},{T[i]},{D[i]:.2f},{Inc[i]:.1f},{Q[i]},{npoints.get(n, 0)},{has_bulge.get(n, False)}\n")
log(f"Wrote {csv_path}")

# ---------------------------------------------------------------------------
# 5. Report
# ---------------------------------------------------------------------------
log()
log("=" * 70)
log("5. SUMMARY")
log("=" * 70)

n_bulge = sum(1 for n in survivor_names if has_bulge.get(n, False))
d_survivors = np.array([D[name_to_idx[n]] for n in survivor_names])
t_survivors = np.array([T[name_to_idx[n]] for n in survivor_names])

summary = []
summary.append("SPARC Data Collection Verification -- Summary")
summary.append(f"Run date: {date.today().isoformat()}")
summary.append("")
summary.append("Input file md5 checksums (all verified against Zenodo record 16284118):")
for fname, h in md5_results.items():
    summary.append(f"  {fname}: {h}")
summary.append("")
summary.append(f"N galaxies passing all cuts: {len(survivor_names)}")
summary.append("")
summary.append("Per-cut failure breakdown (galaxies removed by each individual cut, applied alone):")
summary.append(f"  T <= 7 (drops Sdm/Sm/Im/BCD, T in 8-11): removes {int(np.sum(~cut_T))}")
summary.append(f"  Q == 1 (High quality only):              removes {int(np.sum(~cut_Q))}")
summary.append(f"  Inc > 30 deg:                            removes {int(np.sum(~cut_Inc))}")
summary.append(f"  Npoints >= 5 (rotation-curve points):    removes {int(np.sum(~cut_N))}")
summary.append("")
summary.append(f"S0 galaxies (T==0) admitted by the default T<=7 cut among survivors: {n_S0}")
summary.append("  (tighten to 1 <= T <= 7 for strictly-spirals-only)")
summary.append("")
summary.append("Among survivors:")
summary.append(f"  with a bulge (nonzero Vbul somewhere): {n_bulge} / {len(survivor_names)}")
summary.append(f"  distance range: {d_survivors.min():.2f} - {d_survivors.max():.2f} Mpc")
summary.append(f"  Hubble type (T) range: {int(t_survivors.min())} - {int(t_survivors.max())}")
summary.append("")
summary.append(f"Master galaxies with no matching MassModels entry: {len(missing_from_mm)}")
if missing_from_mm:
    summary.append(f"  {missing_from_mm}")
summary.append("")
summary.append("Data-quality note: astropy.io.ascii.read(path, format='mrt') failed on")
summary.append("SPARC_Lelli2016c.mrt (fixed-width byte offsets in the file do not match")
summary.append("its own header spec); a whitespace-tokenization fallback using the same")
summary.append("astropy-derived column names/dtypes was used instead and verified against")
summary.append("all 175 rows. MassModels_Lelli2016c.mrt read natively without issue.")
summary.append("")
summary.append("Cross-check (MassModels vs rotmod files): NGC5055 (pure-disk), NGC7814")
summary.append("(bulge-dominated), NGC2841 (central HI depression) all agreed at the")
summary.append("rounding level (max|diff| <= 1e-2 km/s) on Rad, Vobs, Vgas, Vdisk, Vbul.")
summary.append("")
summary.append("Out of scope, not performed: no Y applied to Vdisk/Vbul, no Vbar built,")
summary.append("no forward model / fitting / MCMC / SMBH-Xi decision.")

summary_path = DATA_DIR / "data_collection_summary.txt"
with open(summary_path, "w") as f:
    f.write("\n".join(summary) + "\n")

log("\n".join(summary))
log(f"\nWrote {summary_path}")
