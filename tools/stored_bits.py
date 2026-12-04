"""Stored-bit comparison for the bit-identity tools in this directory.

Open a file with raw(Dataset(...)) so values are read as stored (no masking or
scaling). identical(x, y) is True only for the same shape, the same storage
type and the same bits, with byte order normalised: 0.0 and -0.0, NaNs with
different payloads, float32 against float64 and packed against unpacked data
all differ. detail(x, y) describes a difference: max |x - y| over
differing numeric values, textual differences, points holding a NaN in one
array only, or differing bits with equal numeric values. Integer magnitudes
are computed exactly before formatting; floating-point magnitudes may round
or overflow.
"""
import numpy as np


def raw(ds):
    """Read every variable of a netCDF4 Dataset as stored."""
    ds.set_auto_maskandscale(False)
    return ds


def native(a):
    a = np.asarray(a)
    return a.astype(a.dtype.newbyteorder('='), copy=False)


def identical(x, y):
    x, y = native(x), native(y)
    if x.shape != y.shape or x.dtype != y.dtype:
        return False
    if x.dtype.kind == 'O':
        return all(p == q for p, q in zip(x.ravel(), y.ravel()))
    return x.tobytes() == y.tobytes()


class Diff:
    """Accumulates the description of one variable's differences over records."""

    def __init__(self):
        self.maxd = None      # max |x - y|; exact internally for integers
        self.nan_one = 0      # points with a NaN in one array only
        self.bits_only = False
        self.text_diff = False
        self.structure = None  # shape or type mismatch

    def add(self, x, y):
        x, y = native(x), native(y)
        if x.shape != y.shape:
            self.structure = self.structure or 'shape %s vs %s' % (x.shape, y.shape)
            return
        if x.dtype != y.dtype:
            self.structure = self.structure or 'type %s vs %s' % (x.dtype, y.dtype)
            return
        if x.dtype.kind == 'O':
            self.bits_only = self.bits_only or not identical(x, y)
            return
        if x.dtype.kind in 'SU':
            self.text_diff = self.text_diff or not identical(x, y)
            return
        if x.dtype.kind in 'iub':
            ne = x != y
            if ne.any():
                d = max(abs(int(p) - int(q)) for p, q in zip(x[ne].ravel(), y[ne].ravel()))
                self.maxd = d if self.maxd is None else max(self.maxd, d)
            return
        nx, ny = np.isnan(x), np.isnan(y)
        self.nan_one += int(np.count_nonzero(nx != ny))
        ne = ~nx & ~ny & (x != y)
        if ne.any():
            with np.errstate(over='ignore', invalid='ignore'):
                d = float(np.max(np.abs(x[ne].astype(np.float64) - y[ne].astype(np.float64))))
            self.maxd = d if self.maxd is None else max(self.maxd, d)
        if not ne.any() and not (nx != ny).any() and x.tobytes() != y.tobytes():
            self.bits_only = True

    def text(self, fmt='max |d| = %.3e'):
        parts = []
        if self.structure:
            parts.append(self.structure)
        if self.maxd is not None:
            parts.append(fmt % self.maxd)
        if self.nan_one:
            parts.append('NaN in one file only: %d' % self.nan_one)
        if self.text_diff:
            parts.append('text values differ')
        if self.bits_only and not parts:
            parts.append('bits differ, values equal')
        return ', '.join(parts)


def detail(x, y, fmt='max |d| = %.3e'):
    d = Diff()
    d.add(x, y)
    return d.text(fmt)
