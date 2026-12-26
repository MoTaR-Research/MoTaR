import unittest
import numpy as np
from balance import pairs


class BalanceTests(unittest.TestCase):
    def test_asymmetric_masks(self):
        y = np.array([1, 1, 0, 0, 1, 0, -1, 0, 1])
        dom = np.array(list("aaaabbbbc"))
        s = np.array([1.0, 2.0, 1.25, 4.0, 2.0, 2.0, -1.0, 2.0, 5.0])
        x = np.array([9.0, 2.0, 3.0, 4.0, 6.0, 6.0, 11.0, 10.0, 4.0])
        n = np.array([22, 21, 22, 18, 7, 13, 1, 7, 4])
        for width in [None, 0.0, 0.25, 1.0]:
            for loglen in [None, 0.2]:
                rr = pairs(y, dom, s, n, {"x": x}, width, loglen)
                p = [
                    (i, j)
                    for i in range(len(y))
                    for j in range(len(y))
                    if y[i] == 1
                    and y[j] == 0
                    and dom[i] == dom[j]
                    and (width is None or abs(s[i] - s[j]) <= width)
                    and (loglen is None or abs(np.log(n[i]) - np.log(n[j])) <= loglen)
                ]
                self.assertEqual(rr[-1]["pairs"], len(p))
                self.assertEqual(rr[-1]["above"], sum(x[i] > x[j] for i, j in p))
                self.assertEqual(rr[-1]["pos_used"], len(set(i for i, j in p)))
                self.assertEqual(rr[-1]["neg_used"], len(set(j for i, j in p)))
                self.assertEqual(rr[-1]["ties"], sum(x[i] == x[j] for i, j in p))
