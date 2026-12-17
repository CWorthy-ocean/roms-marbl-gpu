#!/usr/bin/env python3
"""Bit-for-bit comparison of two NetCDF files.

usage: python cmp_nc.py A B [--last] [label]
  default: every record of every record variable (same record count needed)
  --last : the last record of A against the last record of B
Variables only in one file are listed and skipped. Values are compared as
stored (no masking or scaling), so identical means identical bits: 0.0 and
-0.0, NaNs with different payloads, and different storage types differ
(byte order is not compared).
Prints max |A-B| per differing variable, and the number of points where only
one file holds a NaN. The record dimension is ocean_time or time in each file;
a file without either has no record variables."""
import sys
import numpy as np
import netCDF4 as nc


def record_dim(ds):
    for name in ('ocean_time', 'time'):
        if name in ds.dimensions:
            return name
    return None


def describe(v, xa, ya):
    """Text for a variable whose stored bytes differ (same shape and type)."""
    if xa.dtype.kind in 'OSU':
        return '%s(values differ)' % v
    if xa.dtype.kind in 'iu':
        d = max(
            abs(int(a) - int(b))
            for a, b in zip(xa.ravel(), ya.ravel())
        )
        return '%s(max diff %.3e)' % (v, d)
    if xa.dtype.kind != 'f':
        d = np.max(np.abs(xa.astype(float) - ya.astype(float)))
        return '%s(max diff %.3e)' % (v, d)
    nx, ny = np.isnan(xa), np.isnan(ya)
    nan_mismatch = int(np.count_nonzero(nx != ny))
    neq = ~nx & ~ny & (xa != ya)
    parts = []
    if neq.any():
        with np.errstate(invalid='ignore', over='ignore'):
            d = np.max(np.abs(xa[neq].astype(float) - ya[neq].astype(float)))
        parts.append('max diff %.3e' % d)
    if nan_mismatch:
        parts.append('NaN in one file only: %d' % nan_mismatch)
    if not parts:
        parts.append('bits differ, values equal')  # signed zeros or NaN payloads
    return '%s(%s)' % (v, ', '.join(parts))


args = [a for a in sys.argv[1:] if not a.startswith('--')]
last = '--last' in sys.argv
A, B = nc.Dataset(args[0]), nc.Dataset(args[1])
A.set_auto_maskandscale(False)
B.set_auto_maskandscale(False)
label = args[2] if len(args) > 2 else ''
ta, tb = record_dim(A), record_dim(B)
na = len(A.dimensions[ta]) if ta else 0
nb = len(B.dimensions[tb]) if tb else 0
only = sorted(set(A.variables) ^ set(B.variables))
bad, n = [], 0
for v in sorted(set(A.variables) & set(B.variables)):
    x, y = A[v], B[v]
    rec = x.ndim > 0 and ta is not None and x.dimensions[0] == ta
    rec_b = y.ndim > 0 and tb is not None and y.dimensions[0] == tb
    if rec != rec_b:
        bad.append('%s(record dimension in one file only)' % v); continue
    if rec:
        if last:
            xa, ya = np.asarray(x[na - 1]), np.asarray(y[nb - 1])
        else:
            if na != nb:
                bad.append('%s(records %d vs %d)' % (v, na, nb)); continue
            xa, ya = np.asarray(x[:]), np.asarray(y[:])
    else:
        xa, ya = np.asarray(x[:]), np.asarray(y[:])
    # compare values, not file byte order
    xa = xa.astype(xa.dtype.newbyteorder('='), copy=False)
    ya = ya.astype(ya.dtype.newbyteorder('='), copy=False)
    n += 1
    if xa.shape != ya.shape:
        bad.append('%s(shape)' % v); continue
    if xa.dtype != ya.dtype:
        bad.append('%s(type %s vs %s)' % (v, xa.dtype, ya.dtype)); continue
    if xa.dtype.kind == 'O':
        same = all(p == q for p, q in zip(xa.ravel(), ya.ravel()))
    else:
        same = xa.tobytes() == ya.tobytes()
    if not same:
        bad.append(describe(v, xa, ya))
print('%s %s: %d variables, records %d vs %d%s, only in one file: %s' % (
    label, 'last record' if last else 'all records', n, na, nb, '', ', '.join(only) if only else 'none'))
print('  RESULT:', 'bit-identical' if not bad else 'DIFFER: ' + ' '.join(bad[:12]))
