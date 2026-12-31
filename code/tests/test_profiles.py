"""Small exact controls for the condition and signed-margin tables."""
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

from profiles import DETECTORS, lengths, margin_profile, selected, slices, summarize

ROOT = Path(__file__).resolve().parents[2]
Y = [0, 1, 0, 1]
NOTES = [
    "attack(none), decoding(None), repetition_penalty(None)",
    "attack(none), decoding(greedy), repetition_penalty(no)",
    "attack(synonym), decoding(None), repetition_penalty(None)",
    "attack(synonym), decoding(sampling), repetition_penalty(yes)",
]


class ProfileTests(unittest.TestCase):
    def test_margin_and_ties(self):
        # Positive scores are smaller. The chosen cut is 2, with ties positive.
        row = margin_profile(Y, [6, 2, 3, 1], Y, [2, 0, 3, 4])
        self.assertEqual((row["sign"], row["cut"], row["tp"], row["fp"]), (-1, 2, 1, 1))
        scale = (sum((d - 1.5)**2 for d in [4, 0, 1, 1]) / 4)**.5
        self.assertAlmostEqual(row["sigma"], scale)
        # The +/-2 contributions cancel and the tie contributes zero.
        for k, key in ((.5, "k05"), (2., "k2"), (5., "k5")):
            self.assertAlmostEqual(row[key], (2 / (1 + np.exp(-k / scale)) - 1) / 4)

    def test_test_labels_cannot_move_fit(self):
        a = margin_profile(Y + [-1], [1, 3, 2, 4, -200], Y, [0, 2, 4, 6])
        b = margin_profile(Y, [1, 3, 2, 4], 1 - np.array(Y), [0, 2, 4, 6])
        for k in ("n_dev", "sign", "cut", "sigma"):
            self.assertEqual(a[k], b[k])
        for k in ("k05", "k2", "k5", "average"):
            self.assertAlmostEqual(a[k], -b[k])
        self.assertAlmostEqual(a["auc"] + b["auc"], 1.)

    def test_invalid_profiles(self):
        for labels, scores in ((Y[:-1], Y), (Y, [Y]), ([0, 0], [0, 1]),
                               ([0, 1, 2], [1, 2, 3]), (Y, [2, np.nan, 4, 6])):
            with self.assertRaises(ValueError):
                selected(labels, scores)
        with self.assertRaises(ValueError):
            margin_profile(Y, [2] * 4, Y, Y)

    def test_controls_have_same_negative_pool(self):
        masks = {(key, name): np.flatnonzero(m).tolist() for key, name, m in slices(NOTES, Y)}
        self.assertEqual(masks, {
            ("attack", "none"): [0, 1], ("attack", "synonym"): [2, 3],
            ("decoding", "greedy"): [0, 1, 2], ("decoding", "sampling"): [0, 2, 3],
            ("repetition_penalty", "no"): [0, 1, 2], ("repetition_penalty", "yes"): [0, 2, 3],
        })

    def test_incomplete_tags(self):
        for bad in (None, "", NOTES[1], NOTES[0] + ", attack(none)",
                    NOTES[0].replace("none", "None"), NOTES[0].replace("none", "other")):
            with self.assertRaises(ValueError):
                list(slices([bad] + NOTES[1:], Y))

    def test_all_task_masks(self):
        pred, labels = {}, {}
        for key in ("R_dev", "R_test", "H_dev", "H_test"):
            r = key.startswith("R")
            labels[key] = {"R2": Y} if r else {"H1": Y + [-1, -1], "H2": Y + [1, 0], "H3": [-1, -1] + Y}
            pred[key] = {m: ([1, 3, 2, 4] if r else [1, 3, 2, 4, 6, 5]) for m in DETECTORS}
        data = summarize(pred, labels, NOTES)
        margins = data["signed_margins"]
        self.assertEqual(margins.groupby("task").n.sum().to_dict(), {"R2": 20, "H2": 30, "H1": 20, "H3": 20})
        self.assertEqual(len(data["raid_conditions"]), 30)
        self.assertTrue(data["raid_conditions"].auc.eq(1).all())

    def test_length_units(self):
        texts = [{"generation": t, "domain": "news"} for t in ("今日 快讯", "摘要\n")]
        self.assertEqual(lengths(texts, "X_zh")[0]["total"], 6)
        self.assertEqual(lengths(texts, "X_fr")[0]["median"], 1.5)
        for data in ([], [{}], [{"generation": " ", "domain": "news"}]):
            with self.assertRaises(ValueError):
                lengths(data, "R_test")

    def test_separate_reference_tables(self):
        def ref(name):
            return pd.read_csv(ROOT / "protocols" / (name + "_reference.csv"))
        supervised = ref("supervised").set_index("method")
        self.assertEqual(set(supervised.index), {"Ghostbuster", "ImBD", "BiScope", "TS-RF", "RADAR"})
        # The paper's summary table and its domain table disagree on two RAID F1 values.
        self.assertEqual(supervised.loc["RADAR", ["raid_f1", "raid_detail_f1"]].tolist(), [.77, .78])
        self.assertEqual(supervised.loc["Ghostbuster", ["raid_f1", "raid_detail_f1"]].tolist(), [.76, .75])
        temps = ref("temperature")
        self.assertEqual(len(temps), 9)
        self.assertEqual(temps.query("low == .7 and high == 1.4").auroc.item(), .980)
        self.assertEqual(ref("surrogate").query("model == 'Falcon 7B'").auroc.item(), .980)
        self.assertEqual(ref("margin").query("method == 'r0'").average.item(), .340)
        self.assertEqual(ref("paraphraser").query("method == 'r0'").pooled.item(), .800)


if __name__ == "__main__":
    unittest.main()
