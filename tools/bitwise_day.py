"""Bitwise comparison of two GPU day history files, variable by variable.
Values are compared as stored (tools/stored_bits.py): 0.0 and -0.0, NaNs with
different payloads and different storage types differ."""
import os
import sys
import numpy as np
from netCDF4 import Dataset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stored_bits import Diff, identical, raw  # noqa: E402

a, b = raw(Dataset(sys.argv[1])), raw(Dataset(sys.argv[2]))
nrec = min(len(a.dimensions['ocean_time']), len(b.dimensions['ocean_time']))
print(f"records compared: {nrec}")
same_all = True
for v in a.variables:
    if v not in b.variables or 'ocean_time' not in a.variables[v].dimensions:
        continue
    first_diff, diff = None, Diff()
    for r in range(nrec):
        x = np.asarray(a.variables[v][r]); y = np.asarray(b.variables[v][r])
        if not identical(x, y):
            if first_diff is None: first_diff = r
            diff.add(x, y)
    if first_diff is None:
        print(f"  {v:12s} bit-identical")
    else:
        same_all = False
        print(f"  {v:12s} DIFFERS from record {first_diff}, {diff.text()}")
print("ALL BIT-IDENTICAL" if same_all else "NOT bit-identical")
