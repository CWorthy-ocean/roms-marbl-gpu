"""Synthetic NetCDF regression tests for tools/cmp_nc.py."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import netCDF4 as nc
import numpy as np


TOOL = Path(__file__).resolve().parents[1] / "tools" / "cmp_nc.py"


class CompareNetCDFTests(unittest.TestCase):

    def compare(self, dtype, a, b, record=True):
        with tempfile.TemporaryDirectory() as directory:
            paths = [
                Path(directory) / "a.nc",
                Path(directory) / "b.nc",
            ]

            for path, values in zip(paths, (a, b)):
                with nc.Dataset(path, "w") as ds:
                    dim = "time" if record else "n"
                    ds.createDimension(dim, len(values))
                    var = ds.createVariable("value", dtype, (dim,))
                    var.set_auto_maskandscale(False)
                    var[:] = np.asarray(values, dtype=dtype)

            result = subprocess.run(
                [sys.executable, str(TOOL), *map(str, paths)],
                capture_output=True,
                text=True,
                timeout=30,
            )

            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout

    def test_signed_integer_adjacent(self):
        text = self.compare("i8", [2**62], [2**62 + 1])
        self.assertIn("DIFFER:", text)
        self.assertIn("max diff 1.000e+00", text)

    def test_unsigned_integer_adjacent(self):
        text = self.compare("u8", [2**64 - 2], [2**64 - 1])
        self.assertIn("DIFFER:", text)
        self.assertIn("max diff 1.000e+00", text)

    def test_signed_integer_extremes(self):
        text = self.compare("i8", [-2**63], [2**63 - 1])
        self.assertIn("max diff 1.845e+19", text)

    def test_integer_identity(self):
        text = self.compare("i8", [2**62], [2**62])
        self.assertIn("RESULT: bit-identical", text)

    def test_character_identity(self):
        text = self.compare("S1", list("ABC"), list("ABC"))
        self.assertIn("RESULT: bit-identical", text)

    def test_character_difference(self):
        text = self.compare("S1", list("ABC"), list("ABD"))
        self.assertIn("DIFFER: value(values differ)", text)

    def test_numeric_characters(self):
        text = self.compare("S1", list("123"), list("124"))
        self.assertIn("DIFFER: value(values differ)", text)

    def test_static_character_difference(self):
        text = self.compare(
            "S1", list("ABC"), list("ABD"), record=False
        )
        self.assertIn("DIFFER: value(values differ)", text)


if __name__ == "__main__":
    unittest.main()
