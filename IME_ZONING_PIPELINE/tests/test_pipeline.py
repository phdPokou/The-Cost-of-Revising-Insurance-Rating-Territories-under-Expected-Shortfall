"""Fast checks independent of the study files, using finite mathematical fixtures."""

from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import networkx as nx
import numpy as np
import pandas as pd

from zoning.core import es, score, require, stream, sources, verify, write, sha
from zoning.market import canonical, valid, project, demand
from zoning.exact import rational, three_dates
from zoning.learning import gradient_test


class Regression(unittest.TestCase):
    def test_fractional_tail(self):
        self.assertAlmostEqual(es([0, 10, 30], 0.95, [0.9, 0.08, 0.02]), 18)
        self.assertAlmostEqual(es([1, 3, 7], 0.5), 17 / 3)
        x = np.array([1.0, 2.0, 3.0, 5.0])
        self.assertAlmostEqual(score(x + 4) - score(x), 7)
        with self.assertRaises(ValueError):
            es([1, np.nan])
        with self.assertRaises(ValueError):
            es([0, 1], 0.95, [0.3, 0.3])

    def test_spatial_witness(self):
        for c in [0, 1, Fraction(9, 8), Fraction(5, 4), 8]:
            fixed, mobile = rational(c)
            self.assertEqual(fixed, Fraction(-177, 8))
            self.assertEqual(mobile - fixed, max(0, Fraction(9, 8) - c))
        self.assertTrue(np.isfinite(three_dates()))

    def test_projection(self):
        z = np.array([0, 0, 1])
        base = np.array([9.0, 10.0, 11.0])
        w = np.ones(3) / 3
        r = project(z, [base], base, w, 0.2)[0]
        self.assertAlmostEqual(r @ w, base @ w)
        self.assertEqual(r[0], r[1])
        np.testing.assert_array_equal(demand(r, base, w, 0.5, 0), w)
        self.assertIsNone(project(z, [base], base, w, 0.01))

    def test_graph(self):
        g = nx.path_graph(3)
        w = np.ones(3) / 3
        self.assertTrue(valid(g, np.array([0, 0, 1]), w, 2, 0.1))
        self.assertFalse(valid(g, np.array([0, 1, 0]), w, 2, 0.1))
        self.assertEqual(canonical([8, 3, 8]), canonical([1, 7, 1]))

    def test_streams(self):
        x = stream(42, 101, "conf", 0).bytes(256)
        self.assertEqual(x, stream(42, 101, "conf", 0).bytes(256))
        self.assertNotEqual(x, stream(42, 101, "select", 0).bytes(256))
        self.assertNotEqual(x, stream(42, 202, "conf", 0).bytes(256))
        with self.assertRaises(ValueError):
            stream(42, 103, "conf", 0)

    def test_huber_gradient(self):
        self.assertLess(gradient_test("cpu"), 1e-9)

    def test_guards(self):
        with self.assertRaises(KeyError):
            require(pd.DataFrame({"a": [1]}), ["b"], "test")
        with self.assertRaises(ValueError):
            require(pd.DataFrame({"a": [np.nan]}), ["a"], "test")
        with TemporaryDirectory() as name:
            folder = Path(name)
            with self.assertRaises(FileNotFoundError):
                sources(folder)
            raw = folder / "raw" / "gaspar_extracted"
            raw.mkdir(parents=True)
            for vintage in ("A", "B"):
                (raw / f"catnat_gaspar_{vintage}.csv").write_text(
                    "test", encoding="utf-8"
                )
            with self.assertRaises(ValueError):
                sources(folder)

    def test_tampering(self):
        with TemporaryDirectory() as name:
            folder = Path(name)
            p = folder / "ledger.csv"
            p.write_text("a\n1\n", encoding="utf-8")
            write(folder / "RESULTS_FREEZE.json", dict(files={p.name: sha(p)}))
            self.assertEqual(verify(folder), 1)
            p.write_text("a\n2\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify(folder)


if __name__ == "__main__":
    unittest.main()
