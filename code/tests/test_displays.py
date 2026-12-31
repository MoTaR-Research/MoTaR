"""The records and the drawing behind the new displays. No model, font or plotting library is needed."""

import re
import sys
import unittest
from pathlib import Path
from xml.etree import ElementTree as ET
import numpy as np
import pandas as pd
from histograms import DRAFTS, EDGES, METHODS, tabulate

ROOT = Path(__file__).resolve().parents[2]
DRAWING = ROOT / "graphics" / "pipeline"


def table(name):
    return pd.read_csv(ROOT / f"{name}.csv")


class HistogramTests(unittest.TestCase):
    def setUp(self):
        self.d = table("results/hart_histogram")

    def test_bins(self):
        for _, g in self.d.groupby(["method", "label"]):
            self.assertEqual((len(g), g["count"].sum()), (100, 2000))
            np.testing.assert_allclose(g.left, np.arange(-30, 70) / 100, atol=1e-12)
            np.testing.assert_allclose(g.right, np.arange(-29, 71) / 100, atol=1e-12)
        self.assertEqual({tuple(k) for k in self.d[["method", "label"]].drop_duplicates().values}, {(m, k) for m in METHODS for k in DRAFTS})

    def test_quartiles_lie_in_their_bins(self):
        for r in table("results/hart_quartiles").itertuples():
            g = self.d[(self.d.method == r.method) & (self.d.label == r.label)]
            total = g["count"].cumsum().to_numpy()
            for share, value in ((0.25, r.q25), (0.5, r.median), (0.75, r.q75)):
                low = np.searchsorted(total, share * 2000)          # the two middle texts may straddle an edge
                high = np.searchsorted(total, share * 2000 + 1)
                self.assertTrue(g.left.iloc[low] - 1e-9 <= value <= g.right.iloc[high] + 1e-9)

    def test_counts_bracket_the_stored_auroc(self):
        auc = table("results/all").query("policy=='full' and domain=='ALL' and task=='H2'").set_index("method").auc
        pairs = table("results/paired_hart").query("domain=='ALL'").set_index(["method", "higher", "lower"]).pooled
        count = {k: g["count"].to_numpy(float) for k, g in self.d.groupby(["method", "label"])}

        def bracket(high, low):
            """AUROC if every tie within a bin were lost, and if every one were won."""
            lost = (high * (np.cumsum(low) - low)).sum() / high.sum() / low.sum()
            return lost, lost + (high * low).sum() / high.sum() / low.sum()

        for m in METHODS:
            a, b = bracket(count[m, "G"] + count[m, "G-edit"], count[m, "H"] + count[m, "H-edit"])
            self.assertTrue(a <= auc[m] <= b)
            for high, low in (("G", "H"), ("G", "H-edit"), ("G-edit", "H"), ("G-edit", "H-edit"), ("H-edit", "H"), ("G", "G-edit")):
                a, b = bracket(count[m, high], count[m, low])
                self.assertTrue(a <= pairs[m, high, low] <= b, (m, high, low))

    def test_tabulate(self):
        kind = np.repeat(DRAFTS, 3)
        value = np.tile([-0.30, 0.07, 0.6999], 4)
        counts, quartiles = tabulate(kind, {m: value for m in METHODS})
        one = counts[(counts.method == "crc") & (counts.label == "H")]
        self.assertEqual(one.loc[one["count"] > 0, "left"].tolist(), [-0.30, 0.07, 0.69])
        self.assertEqual(set(quartiles["median"]), {0.07})
        for bad in (-0.31, 0.70, np.nan):
            with self.assertRaises(ValueError):
                tabulate(kind, {m: np.r_[bad, value[1:]] for m in METHODS})

    def test_edges(self):
        """A score on an edge opens its bin. The next smaller number still belongs to the bin before."""
        value = np.r_[EDGES[:-1], np.nextafter(EDGES[1:], -np.inf)]
        kind = np.repeat(DRAFTS, len(value))
        counts, _ = tabulate(kind, {m: np.tile(value, 4) for m in METHODS})
        self.assertTrue((counts["count"] == 2).all())
        value = np.full(4, np.nextafter(0.07, -np.inf))
        counts, _ = tabulate(DRAFTS, {m: value for m in METHODS})
        self.assertEqual(set(counts.loc[counts["count"] > 0, "left"]), {0.06})
        for bad in (np.nextafter(-0.30, -np.inf), 0.70):
            with self.assertRaises(ValueError):
                tabulate(DRAFTS, {m: np.r_[bad, value[1:]] for m in METHODS})


class LanguageTests(unittest.TestCase):
    def test_published_values(self):
        p = table("protocols/published_languages")
        self.assertEqual(p.groupby("detector").size().to_dict(), {k: 15 for k in ("Binoculars", "Fast-DetectGPT", "IRM", "NTS")})
        self.assertTrue((p.n == 2 * p.positive).all() and p.auroc.between(0, 1).all())
        ours = table("results/languages").query("method=='r0'").set_index(["split", "calibration"]).auc
        english = table("results/all").query("policy=='full' and domain=='news' and method=='r0'").set_index("task").auc
        for r in p[p.detector == "NTS"].itertuples():
            v = english[f"H{r.level}"] if r.language == "en" else ours[f"X_{r.language}", f"H{r.level}"]
            self.assertLessEqual(abs(v - r.auroc), 0.0005 + 1e-9)


class DrawingTests(unittest.TestCase):
    """Figure 2 shows exact values of the constructed example, and both editable files are the same drawing."""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(DRAWING))
        import example

        cls.example = example
        cls.svg = ET.parse(DRAWING / "fig_pipeline.svg").getroot()
        cls.paths = {e.get("id"): e for e in cls.svg.findall(".//{*}path")}

    def box(self, element):
        xy = np.array([[float(v) for v in m] for m in re.findall(r"[ML](-?[\d.]+) (-?[\d.]+)", element.get("d"))])
        return *xy.min(0), *xy.max(0)

    def test_example_matches_the_scorer(self):
        v = self.example.values()                                   # compares both branches, the offset and the score
        np.testing.assert_allclose(v["double"], 4 * v["half"], atol=1e-12)

    def test_ribbons(self):
        p, low, high, _ = self.example.rows()
        cells = [e for e in self.paths.values() if e.get("data-cell")]
        self.assertEqual(len(cells), p.size)
        left = min(self.box(e)[0] for e in cells)
        width = max(self.box(e)[2] for e in cells) - left
        for e in cells:
            i, j = map(int, e.get("data-cell").split(","))
            x0, _, x1, _ = self.box(e)
            np.testing.assert_allclose([(x0 - left) / width, (x1 - left) / width], [low[i, j], high[i, j]], atol=2e-5)

    def test_per_word_values(self):
        """Each column has one scale and one zero line, and its rows follow the words and their ribbons."""
        v, bars = self.example.values(), {}
        for e in self.paths.values():
            if e.get("data-value"):
                key, row = e.get("data-value").split(",")
                bars.setdefault(key, {})[int(row)] = self.box(e)
        self.assertEqual(set(bars), {"r", "tail", "weight"})
        ribbon = {int(e.get("data-cell").split(",")[0]): self.box(e)[1] for e in self.paths.values() if e.get("data-cell")}
        for key, rows in bars.items():
            zero = np.median([x for x0, _, x1, _ in rows.values() for x in (x0, x1)])
            length = np.array([(x1 - x0) * (1 if x1 > zero + 1e-6 else -1) for x0, _, x1, _ in (rows[i] for i in range(4))])
            np.testing.assert_allclose(length / v[key], length[0] / v[key][0], rtol=2e-3)
            self.assertTrue(all(abs(rows[i][1] - ribbon[i]) < 1e-3 for i in range(4)))

    def test_printed_values(self):
        v, text = self.example.values(), [e.text for e in self.svg.findall(".//{*}text")]
        for key in ("scale_forward", "scale_reflected"):                # divisors, shown as operations
            self.assertIn("\u00f7 %.3f" % v[key], text)
        self.assertIn(("= %.3f" % v["score"]).replace("-", "\u2212"), text)
        self.assertEqual(sum(t.startswith("=") for t in text), 1)       # the score is the only result
        self.assertEqual([t for t in text if t in (self.example.CONTEXT, *self.example.WORDS)], [self.example.CONTEXT, *self.example.WORDS])

    def test_drawio_is_the_same_drawing(self):
        root = ET.parse(DRAWING / "fig_pipeline.drawio").getroot()
        cells = {c.get("id"): c for c in root.iter("mxCell")}
        labels = {e.get("id"): e.text for e in self.svg.findall(".//{*}text")}
        self.assertEqual({k: c.get("value") for k, c in cells.items() if c.get("style", "").startswith("text;")}, labels)
        self.assertTrue(set(self.paths) <= set(cells))
        self.assertFalse(any("image" in c.get("style", "") for c in cells.values()))


if __name__ == "__main__":
    unittest.main()
