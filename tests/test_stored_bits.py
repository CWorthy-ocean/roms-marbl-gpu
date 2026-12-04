"""Regression tests for shared stored-value comparisons."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "tools")
)

from stored_bits import Diff, detail, identical


class StoredBitsTests(unittest.TestCase):

    def check_text(self, a, b, expected):
        self.assertEqual(identical(a, b), not expected)
        self.assertEqual(detail(a, b), expected)

    def test_character_identity(self):
        a = np.array([b"a"], dtype="S1")
        self.check_text(a, a.copy(), "")

    def test_character_difference(self):
        self.check_text(
            np.array([b"a"], dtype="S1"),
            np.array([b"b"], dtype="S1"),
            "text values differ",
        )

    def test_numeric_characters(self):
        self.check_text(
            np.array([b"1"], dtype="S1"),
            np.array([b"2"], dtype="S1"),
            "text values differ",
        )

    def test_unicode_difference(self):
        self.check_text(
            np.array(["a"], dtype="U1"),
            np.array(["b"], dtype="U1"),
            "text values differ",
        )

    def test_empty_characters(self):
        a = np.array([], dtype="S1")
        self.check_text(a, a.copy(), "")

    def test_text_difference_accumulation(self):
        a = np.array([b"a"], dtype="S1")
        b = np.array([b"b"], dtype="S1")
        d = Diff()
        d.add(a, b)
        d.add(a, a)
        self.assertEqual(d.text(), "text values differ")

    def check_integer(self, a, b, expected):
        self.assertFalse(identical(a, b))
        d = Diff()
        d.add(a, b)
        self.assertEqual(d.maxd, expected)
        self.assertIsInstance(d.maxd, int)

    def test_int64_adjacent(self):
        self.check_integer(
            np.array([2**62], dtype="i8"),
            np.array([2**62 + 1], dtype="i8"),
            1,
        )

    def test_uint64_adjacent(self):
        self.check_integer(
            np.array([2**64 - 2], dtype="u8"),
            np.array([2**64 - 1], dtype="u8"),
            1,
        )

    def test_int64_extremes(self):
        self.check_integer(
            np.array([-2**63], dtype="i8"),
            np.array([2**63 - 1], dtype="i8"),
            2**64 - 1,
        )

    def test_empty_float(self):
        a = np.array([], dtype="f8")
        self.assertTrue(identical(a, a.copy()))
        self.assertEqual(detail(a, a.copy()), "")

    def test_signed_zero(self):
        a, b = np.array([0.0]), np.array([-0.0])
        self.assertFalse(identical(a, b))
        self.assertEqual(
            detail(a, b), "bits differ, values equal"
        )

    def test_byte_order(self):
        a = np.array([1.25], dtype="<f8")
        b = np.array([1.25], dtype=">f8")
        self.assertTrue(identical(a, b))
        self.assertEqual(detail(a, b), "")

    def test_float_overflow(self):
        m = np.finfo("f8").max
        a, b = np.array([m]), np.array([-m])
        self.assertFalse(identical(a, b))
        d = Diff()
        d.add(a, b)
        self.assertTrue(np.isposinf(d.maxd))


if __name__ == "__main__":
    unittest.main()
