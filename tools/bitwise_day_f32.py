"""Compare a float32 GPU history file against a double reference:
equal iff float32(ref) == new bitwise, record by record.
Values are compared as stored (tools/stored_bits.py): 0.0 and -0.0, NaNs with
different payloads and different storage types differ."""
import os
import sys
import numpy as np
from netCDF4 import Dataset
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stored_bits import Diff, identical, native, raw  # noqa: E402
ref, new = raw(Dataset(sys.argv[1])), raw(Dataset(sys.argv[2]))
nrec = min(len(ref.dimensions['ocean_time']), len(new.dimensions['ocean_time']))
print(f"records: ref {len(ref.dimensions['ocean_time'])} new {len(new.dimensions['ocean_time'])} compared {nrec}")
ok = True
for v in ref.variables:
    if v not in new.variables or 'ocean_time' not in ref.variables[v].dimensions:
        print(f"  {v:12s} missing in new" if v not in new.variables else ""); ok = ok and (v in new.variables); continue
    nv = new.variables[v]
    first, diff = None, Diff()
    for r in range(nrec):
        x = native(ref.variables[v][r]); y = native(nv[r])
        if nv.dtype == np.float32:
            x = x.astype(np.float32)
        if not identical(x, y):
            if first is None: first = r
            diff.add(x, y)
    tag = f"{nv.dtype}"
    if first is None:
        print(f"  {v:12s} [{tag}] identical to float32(ref)" if nv.dtype == np.float32 else f"  {v:12s} [{tag}] bit-identical")
    else:
        ok = False
        print(f"  {v:12s} [{tag}] DIFFERS from record {first}, {diff.text()}")
print("ALL MATCH" if ok else "MISMATCH")
