"""The check of paper statements must refuse bad records and notice every wrong or extra number."""

import tempfile
import unittest
from pathlib import Path
import numpy as np
from reported import collect, number, printed, problems, records, same


class ReportedTests(unittest.TestCase):
    def test_paper_statements(self):
        claims, added = collect()
        self.assertEqual(added + problems(claims), [])

    def test_nonfinite_records(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name, cell in [("blank", ""), ("text", "nan"), ("infinite", "inf"), ("negative", "-inf")]:
                (root / f"{name}.csv").write_text(f"key,n,auc\na,1,0.5\nb,2,{cell}\n")
                with self.assertRaises(ValueError):
                    records(name, root=root)
                self.assertEqual(records(name, "key=='a'", root=root).auc.item(), 0.5)
                self.assertEqual(len(records(name, columns=["n"], root=root)), 2)
            with self.assertRaises(ValueError):
                records("blank", "key=='c'", root=root)

    def test_values(self):
        for bad in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                number(bad)
            self.assertEqual(len(problems([("x", "reaches 0.5", [bad])])), 1)
        for bad in (True, "0.5", None, np.array([0.5, 0.6])):
            with self.assertRaises(TypeError):
                number(bad)
        with self.assertRaises(ValueError):
            same([91, 90])

    def test_statements(self):
        text = "On L2 and GPT-3, F1 falls by -1.5 pp [-2.0, 0.1] on 1,045 texts in ten of twelve groups (95% interval)"
        self.assertEqual(printed(text), ["-1.5", "-2.0", "0.1", "1045", "10", "12"])
        good = [-1.46, -2.04, 0.149, 1045, 10, 12]
        self.assertEqual(problems([("x", text, good)]), [])
        for i in range(len(good)):
            wrong = list(good)
            wrong[i] += 1
            self.assertEqual(len(problems([("x", text, wrong)])), 1)
        self.assertEqual(len(problems([("x", text, good[:-1])])), 1)
        self.assertEqual(len(problems([("x", text, good + [1])])), 1)


if __name__ == "__main__":
    unittest.main()
