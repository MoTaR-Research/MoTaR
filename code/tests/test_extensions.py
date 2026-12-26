"""The added intervals reuse earlier draws. Small arrays, checked by direct counting."""

import unittest
import numpy as np
import pandas as pd
from benchmark import TASKS
from extension_intervals import edited_pairs, evobench, reflection
from grouped import bootstrap_groups
from paired import bootstrap


class ExtensionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(139)

    def test_reflection_uses_the_primary_draws(self):
        info, scores = {}, {}
        for c, n in (("R", 60), ("H", 80)):
            y = {t: self.rng.permutation(np.arange(n) % 2) for t in TASKS if t[0] == c}
            info[c] = dict(y=y, base=np.arange(n), domain=np.array(["a", "b"])[np.arange(n) % 4 // 2])
            scores[c + "_test"] = pd.DataFrame(self.rng.normal(size=(n, 4)), columns=["crc", "meanstd", "r0", "signed"])
        cuts = {(m, t): (1, 0.0) for m in scores["R_test"] for t in TASKS}
        arms = {m: {t: dict(score=scores[t[0] + "_test"][m].values, config=(1, 0.0)) for t in TASKS} for m in scores["R_test"]}
        _, full = bootstrap(info, arms, "crc", iterations=200)
        order = list(full["order"])
        gap = 100 * (full["draws"][:, order.index("meanstd"), :, 0] - full["draws"][:, order.index("signed"), :, 0])
        macro, level2 = reflection(info, scores, cuts, iterations=200)
        for row, draws in ((macro, gap.mean(1)), (level2, gap[:, TASKS.index("H2")])):
            np.testing.assert_allclose([row["lower_pp"], row["upper_pp"]], np.quantile(draws, [0.025, 0.975]), atol=1e-10)
        self.assertEqual((macro["n"], level2["n"]), (140, 80))

    def test_edited_pairs(self):
        kinds = ["H", "H-edit", "G", "G-edit"]
        table = pd.DataFrame([(f"{i:03d}", ["arxiv", "news"][i % 2], k) for i in range(40) for k in kinds], columns=["f", "d", "k"])
        table["new"], table["old"] = self.rng.integers(0, 4, (2, len(table)))
        table = table.sample(frac=1, random_state=1).reset_index(drop=True)
        out = edited_pairs(table.f, table.d, table.k, table.new.values, table.old.values)
        self.assertEqual([r["contrast"].rsplit("_", 1)[1] for r in out], ["ALL", "arxiv", "news"])
        for r in out:
            use = table if r["n"] == 40 else table[table.d == r["contrast"].rsplit("_", 1)[1]]
            change = []
            for _, one in sorted(use.groupby("f")):
                one = one.set_index("k")
                win = lambda s: (np.sign(one.loc["G-edit", s] - one.loc["H-edit", s]) + 1) / 2
                change.append(100 * (win("new") - win("old")))
            self.assertAlmostEqual(r["delta_pp"], np.mean(change))
            stream = np.random.default_rng(8762)
            draws = [np.mean(np.array(change)[row]) for _ in range(64) for row in stream.integers(0, len(change), (64, len(change)))]
            np.testing.assert_allclose([r["lower_pp"], r["upper_pp"]], np.quantile(draws, [0.025, 0.975]))

    def test_evobench_sign_and_shared_weights(self):
        n = 48
        y, group = np.arange(n) % 2, np.arange(n) // 2
        domain = np.array(["writing", "xsum"])[group % 2]
        scores = pd.DataFrame(self.rng.integers(0, 9, (n, 4)) / 4 + y[:, None] * [0.2, 0.9, 0.5, 0.1], columns=["crc", "r0", "no_mode", "no_tail"])
        rules = {"crc": (1, 0.0), "r0": (1, 0.3), "no_mode": (1, 0.0), "no_tail": (-1, 0.0)}
        out = evobench(y, domain, group, scores, rules, blocks=3, size=5)

        def area(name, weight):
            s = scores[name].values * rules[name][0]
            pair = np.outer(weight * (y == 1), weight * (y == 0))
            gap = s[:, None] - s[None]
            return (pair * ((gap > 0) + 0.5 * (gap == 0))).sum() / pair.sum()

        stream = np.random.default_rng(776043)
        weights = np.concatenate([bootstrap_groups(group, domain, 5, stream) for _ in range(3)])
        for r, name in zip(out, ("r0", "no_mode", "no_tail")):
            self.assertAlmostEqual(r["delta_pp"], 100 * (area("crc", np.ones(n)) - area(name, np.ones(n))))
            draws = [100 * (area("crc", w) - area(name, w)) for w in weights]
            np.testing.assert_allclose([r["lower_pp"], r["upper_pp"]], np.quantile(draws, [0.025, 0.975]))
            self.assertEqual((r["draws"], r["n"]), (15, 24))


if __name__ == "__main__":
    unittest.main()
