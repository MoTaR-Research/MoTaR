"""Independent checks of the identities stated in the paper, by direct enumeration."""

import unittest
import numpy as np
import torch
from motar import Config, from_logits, score_many
from detectors import stable_nts

A = 1 / 0.7 - 1 / 1.4


def law(z):
    z = z - z.max()
    p = np.exp(z)
    return z, p / p.sum()


class IdentityTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(139)

    def sample(self, sharp, greedy, n=23, v=61):
        x = self.rng.normal(size=(n, v)) * sharp
        y = x.argmax(1) if greedy else self.rng.integers(0, v, n)
        return x, y

    def test_two_branch_form(self):
        """|d| - mean(e) over a * mean(sd) equals the forward or reflected centered logit."""
        branches = set()
        for sharp, greedy in [(1.0, False), (2.5, False), (1.0, True), (2.5, True)]:
            x, y = self.sample(sharp, greedy)
            r, sd, e, d = [], [], [], []
            for row, t in zip(x, y):
                z, p = law(row)
                low = row / 0.7 - np.log(np.exp(row / 0.7).sum())
                high = row / 1.4 - np.log(np.exp(row / 1.4).sum())
                delta = low - high
                mu = p @ z
                r.append(z[t] - mu)
                sd.append(np.sqrt(p @ (z - mu) ** 2))
                e.append(p @ delta)
                d.append(delta[t])
            r, sd, e, d = map(np.mean, (r, sd, e, d))
            direct = (abs(d) - e) / (A * sd)
            closed = (r if d >= 0 else -r - 2 * e / A) / sd
            branches.add(bool(d >= 0))
            self.assertAlmostEqual(direct, closed, places=10)
            f = from_logits(torch.tensor(x), torch.tensor(y))
            self.assertAlmostEqual(stable_nts(f)["meanstd"], direct, places=4)
        self.assertEqual(branches, {True, False})

    def test_modal_term(self):
        """Mean shift, ridge minimizer and branch variance at one prefix, with a tied mode."""
        row = np.round(self.rng.normal(size=40), 1)
        row[:2] = row.max() + 0.5
        z, p = law(row)
        mu, top = p @ z, z == 0
        q, H = p[top].sum(), -(p @ np.log(p))
        h, r = top - q, z - mu
        gamma = -mu / (1 - q)
        new = np.where(top, p * 0.2 / q, p * 0.8 / (1 - q))
        self.assertAlmostEqual(new @ r, gamma * (0.2 - q))
        b = gamma / (1 + H)

        def loss(c):
            return p @ (r - c * h) ** 2 + H * c * c * (p @ h**2)

        self.assertTrue(loss(b) < min(loss(b - 1e-3), loss(b + 1e-3)))
        for s, lam in [(1, 0.5), (-1, 2.0)]:
            g = 3 * 0.7**2 * lam * b
            var = p @ r**2 + g * g * q * (1 - q) + 2 * s * g * q * mu
            self.assertAlmostEqual(p @ (s * r - g * h) ** 2, var)

    def test_soft_maximum(self):
        x, y = self.sample(1.5, False)
        f = from_logits(torch.tensor(x), torch.tensor(y))
        out = score_many(f, [0, len(y)], Config(), details=True)
        gap = max(out["positive"][0], out["negative"][0]) - out["mixture"][0]
        self.assertTrue(0 <= gap <= 0.125 * np.log(2) + 1e-12)

    def test_position_weights(self):
        """The mean of 3 t^2 over positions is 1 - 1/(4 n^2), not exactly one."""
        for n in (1, 2, 7, 511):
            position = (np.arange(1, n + 1) - 0.5) / n
            self.assertAlmostEqual(np.mean(3 * position**2), 1 - 1 / (4 * n * n), places=12)

    def test_zero_entropy(self):
        """Without entropy there is no tail weight, and the tail term is zero."""
        x, y = self.sample(1.5, False)
        f = from_logits(torch.tensor(x), torch.tensor(y))
        f["entropy"] = np.zeros_like(f["entropy"])
        out = score_many(f, [0, len(y)], details=True)
        self.assertEqual(out["support"][0], 0.0)
        self.assertEqual(out["score"][0], out["mixture"][0])

    def test_equal_likelihood_example(self):
        """The two texts of the opening example share a likelihood at every temperature."""
        z = torch.tensor([[0.0, -1.0, -2.0]] * 2)
        for beta in (0.2, 1.0, 5.0):
            lp = (beta * z).log_softmax(-1)
            a, b = lp[0, 0] + lp[1, 2], lp[0, 1] + lp[1, 1]
            self.assertAlmostEqual(float(a), float(b), places=5)
        one = [from_logits(z, torch.tensor(t)) for t in ([0, 2], [1, 1])]
        s = [score_many(f, [0, 2], details=True) for f in one]
        self.assertNotAlmostEqual(s[0]["support"][0], s[1]["support"][0], places=2)


if __name__ == "__main__":
    unittest.main()
