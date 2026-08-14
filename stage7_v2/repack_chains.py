#!/usr/bin/env python3
"""
repack_chains.py
================
Shrink the Stage 7 HDF5 chains in place-ish, without losing anything Stages 8,
8b or 9 read.

emcee's HDFBackend writes uncompressed float64.  MCMC chains compress far better
than generic float data because several blob columns are constant or nearly so
(f_r = 1 and mass_closure = 1 throughout the baseline arm, eta_outer_extrap = 0
almost everywhere), and because adjacent samples are correlated.

Measured on a real ndim=7 chain (200 walkers, 20000 steps, 761 MB):

    gzip level 4, float64    83.2 MB     9.2x     10 s
    gzip level 4, float32    42.1 MB    18.1x      6 s

float32 keeps ~7 significant digits.  On log10 m22 ~ -0.7 that is a precision of
about 1e-7 against posterior widths of order 0.05, so quantiles, tau and every
Stage 8 quantity are unaffected.  float64 is the default here anyway; pass
--float32 to take the extra 2x.

The output stays a valid HDF5 file readable by h5py and by emcee's HDFBackend,
so nothing downstream changes.

Each file is verified before the original is removed: shapes, dtypes-as-values
and the `iteration` attribute must all match.  --keep skips deletion entirely.

Usage
-----
  python repack_chains.py --dir stage7_v2                 # dry run, reports sizes
  python repack_chains.py --dir stage7_v2 --apply
  python repack_chains.py --dir stage7_v2 --apply --float32
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np


def repack_one(src, dst, level, f32):
    import h5py
    with h5py.File(src, 'r') as a, h5py.File(dst, 'w') as b:
        for gname in a.keys():
            g, h = a[gname], b.create_group(gname)
            for k, v in g.attrs.items():
                h.attrs[k] = v
            for k in g.keys():
                d = g[k][()]
                if f32:
                    if d.dtype == np.float64:
                        d = d.astype(np.float32)
                    elif d.dtype.names and all(
                            d.dtype[n] == np.float64 for n in d.dtype.names):
                        d = d.astype([(n, 'f4') for n in d.dtype.names])
                h.create_dataset(k, data=d, compression='gzip',
                                 compression_opts=level)


def verify(src, dst, f32):
    """Structural check plus a value check on a sample of the chain."""
    import h5py
    with h5py.File(src, 'r') as a, h5py.File(dst, 'r') as b:
        if set(a.keys()) != set(b.keys()):
            return 'group mismatch'
        for gname in a.keys():
            g, h = a[gname], b[gname]
            if set(g.keys()) != set(h.keys()):
                return f'dataset mismatch in {gname}'
            for k, v in g.attrs.items():
                if k not in h.attrs or np.any(h.attrs[k] != v):
                    return f'attr {k} mismatch'
            for k in g.keys():
                if g[k].shape != h[k].shape:
                    return f'{k} shape mismatch'
                x, y = g[k][()], h[k][()]
                if x.dtype.names:
                    for n in x.dtype.names:
                        if not np.allclose(np.asarray(x[n], float),
                                           np.asarray(y[n], float),
                                           rtol=1e-5 if f32 else 0,
                                           atol=1e-6 if f32 else 0,
                                           equal_nan=True):
                            return f'{k}.{n} values differ'
                elif not np.allclose(x, y, rtol=1e-5 if f32 else 0,
                                     atol=1e-6 if f32 else 0, equal_nan=True):
                    return f'{k} values differ'
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description='Compress Stage 7 HDF5 chains.')
    ap.add_argument('--dir', required=True)
    ap.add_argument('--level', type=int, default=4, choices=range(1, 10))
    ap.add_argument('--float32', action='store_true',
                    help='store as float32 for a further ~2x; harmless at the '
                         'precision Stage 8 needs')
    ap.add_argument('--apply', action='store_true',
                    help='actually write; without this it only reports')
    ap.add_argument('--keep', action='store_true',
                    help='keep the originals after verifying')
    a = ap.parse_args(argv)

    files = sorted(glob.glob(os.path.join(a.dir, 'chain_*.h5')))
    files = [f for f in files if not f.endswith('.repack.h5')]
    if not files:
        raise SystemExit(f'no chain_*.h5 in {a.dir}')
    total = sum(os.path.getsize(f) for f in files)
    print(f'  {len(files)} chains, {total/1e9:.1f} GB')
    if not a.apply:
        est = 9.2 if not a.float32 else 18.1
        print(f'  dry run. gzip level {a.level}'
              f'{" + float32" if a.float32 else ""} would give roughly '
              f'{total/1e9/est:.1f} GB ({est:.0f}x)')
        print(f'  estimated time {len(files)*(6 if a.float32 else 10)/60:.0f} min')
        print('  rerun with --apply')
        return 0

    t0 = time.time()
    done = new_total = 0
    for i, src in enumerate(files, 1):
        dst = src + '.repack.h5'
        try:
            repack_one(src, dst, a.level, a.float32)
            err = verify(src, dst, a.float32)
            if err:
                print(f'  [FAIL] {os.path.basename(src)}: {err}; original kept')
                os.remove(dst)
                continue
            s0, s1 = os.path.getsize(src), os.path.getsize(dst)
            if a.keep:
                new_total += s0 + s1
            else:
                os.remove(src)
                os.rename(dst, src)
                new_total += s1
            done += 1
            print(f'  [{i:>3}/{len(files)}] {os.path.basename(src):<44}'
                  f'{s0/1e6:7.0f} -> {s1/1e6:6.1f} MB  ({s0/s1:4.1f}x)')
        except Exception as exc:
            print(f'  [ERROR] {os.path.basename(src)}: {exc}; original kept')
            if os.path.exists(dst):
                os.remove(dst)

    print(f'\n  repacked {done}/{len(files)} in {(time.time()-t0)/60:.1f} min')
    print(f'  {total/1e9:.1f} GB -> {new_total/1e9:.1f} GB'
          f'  (freed {(total-new_total)/1e9:.1f} GB)')
    if a.keep:
        print('  originals kept (--keep); delete the *.repack.h5 or the '
              'originals yourself')
    return 0


if __name__ == '__main__':
    sys.exit(main())
