"""NetCDF character regression tests for all three comparison tools."""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import netCDF4 as nc
import numpy as np

TOOLS = Path(__file__).resolve().parents[1] / "tools"

TOOLS_AND_VERDICTS = (
    ("bitwise_day.py", "ALL BIT-IDENTICAL", "NOT bit-identical"),
    ("bitwise_day_f32.py", "ALL MATCH", "MISMATCH"),
    ("gpu_bitwise_pair.py", "RESULT: bit-identical",
     "RESULT: 2 differences"),
)


class CharacterCLITests(unittest.TestCase):

    def check_case(self, left, right, same):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            for tag, value in (("A", left), ("B", right)):
                path = root / f"test{tag}_his.nc"

                with nc.Dataset(path, "w") as ds:
                    ds.createDimension("ocean_time", 1)
                    ds.createDimension("n", 1)
                    v = ds.createVariable(
                        "character", "S1", ("ocean_time", "n")
                    )
                    v[:] = np.array([[value]], dtype="S1")

                shutil.copyfile(
                    path, root / f"test{tag}_rst.nc"
                )

            env = dict(
                os.environ,
                ROMS_GPU_OUTPUT=str(root),
                ROMS_GPU_PREFIX="test",
            )

            for tool, equal, different in TOOLS_AND_VERDICTS:
                with self.subTest(tool=tool):
                    args = (
                        ["A", "B"]
                        if tool == "gpu_bitwise_pair.py"
                        else [
                            str(root / "testA_his.nc"),
                            str(root / "testB_his.nc"),
                        ]
                    )

                    result = subprocess.run(
                        [sys.executable, str(TOOLS / tool), *args],
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=30,
                    )

                    self.assertEqual(
                        result.returncode, 0, result.stderr
                    )
                    self.assertEqual(result.stderr, "")
                    self.assertEqual(
                        result.stdout.strip().splitlines()[-1],
                        equal if same else different,
                    )

                    if not same:
                        self.assertIn(
                            "text values differ", result.stdout
                        )

    def test_identical_characters(self):
        self.check_case(b"a", b"a", True)

    def test_different_characters(self):
        self.check_case(b"a", b"b", False)

    def test_numeric_characters(self):
        self.check_case(b"1", b"2", False)


if __name__ == "__main__":
    unittest.main()
