"""Check the rank expansion and the finite mode-only shift identity, including ties."""

import unittest
import numpy as np
from geometry import curve, interval_blocks
from motar import rank_residual


class GeometryTests(unittest.TestCase):
    def test_curve(self):
        rng = np.random.default_rng(21)
        cases = [[1, 1, 0, 0, -3], [4, 4, 4], [0, 0, 0, 3]]
        cases += [rng.integers(-3, 4, size=11) for _ in range(35)]
        grid, weights = np.polynomial.legendre.leggauss(10)
        for example in cases:
            z, p, levels, cdf, lo, hi = interval_blocks(example)
            if len(levels) == 1:
                np.testing.assert_allclose(curve(z, [0.38]), 0.0, atol=5.0e-14)
                continue
            mu = p @ z
            r = z - mu
            q = float(cdf[0])
            h = (z == 0).astype(float) - q
            b = curve(z, cdf[:-1])
            np.testing.assert_allclose(b @ -np.diff(levels), r, atol=1.0e-12)
            np.testing.assert_allclose(b[:, 0], h, atol=1.0e-12)
            np.testing.assert_allclose(p @ b, 0.0, atol=1.0e-12)
            self.assertAlmostEqual(p @ (r * h), -q * mu)
            for theta in [-3.0, -0.25, 0.0, 0.25, 3.0]:
                pi = p * np.exp(theta * (z == 0))
                pi /= pi.sum()
                self.assertAlmostEqual(pi @ r, -mu * (pi @ h) / (1 - q))
            for k in [1, 4, 8, 16]:
                v = np.zeros_like(z)
                prev = 0.0
                for right in cdf:
                    t = np.clip(prev + (grid + 1) * 0.5 * (right - prev), 0.0, 1.0)
                    v += curve(z, t) @ (
                        weights
                        * 0.5
                        * (right - prev)
                        * (k + 1)
                        * np.sqrt(2 * k + 1)
                        * t ** (k - 1)
                    )
                    prev = right
                phi = rank_residual(lo, hi - lo, k)
                np.testing.assert_allclose(v, phi, atol=1.0e-11)
                self.assertAlmostEqual(p @ phi, 0.0)
                self.assertLessEqual(p @ phi**2, 1.0 + 1.0e-12)

    def test_tied_example(self):
        z, p, levels, cdf, lo, hi = interval_blocks([0.0, 0.0, -np.log(2)])
        np.testing.assert_allclose(p, [0.4, 0.4, 0.2])
        self.assertAlmostEqual(p @ ((lo + hi) / 2), 0.5)
        self.assertAlmostEqual(p @ (lo + p / 2), 0.34)

    def test_same_logit_sum(self):
        # Token choices (top, bottom) and (middle, middle).
        z, p, levels, cdf, lo, hi = interval_blocks([1.0, 0.0, -1.0])
        a, b = np.array([0, 2]), np.array([1, 1])
        self.assertEqual(z[a].sum(), z[b].sum())
        self.assertNotEqual(curve(z, cdf[:1])[a].sum(), curve(z, cdf[:1])[b].sum())
        w = rank_residual(lo, hi - lo, 8)
        self.assertNotAlmostEqual(w[a].mean(), w[b].mean())
